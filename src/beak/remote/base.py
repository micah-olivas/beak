"""Base class for remote job management with shared lifecycle methods"""

import re
import json
import os
import threading
import time
import shlex
import shutil
import pandas as pd
from pathlib import Path

from contextlib import contextmanager
from fabric import Connection
from datetime import datetime, timedelta
from typing import Dict, Optional


def job_script_preamble(remote_job_path: str, cleanup: str = "") -> str:
    """Shell lines that start a job script and record how it ends.

    Writes the start time and RUNNING to status.txt, and defines
    `record_end STATUS [note]`, which writes the end time and the final
    status. Scripts call `record_end` instead of writing status.txt
    themselves, so every job has both times.

    `set -e` alone does not catch every error: beak's scripts pipe tools
    through `tee`, and without `pipefail` a pipeline's exit status is tee's,
    so a failed `mmseqs search` reads as success. The ERR trap records FAILED
    before `set -e` exits, so a crash never leaves status.txt at RUNNING.
    Commands in an `if` test or an `||` list don't fire the trap, so
    deliberate best-effort steps (`cmd || echo skipped`) still work.

    `cleanup` is a space-separated list of paths or globs to delete on
    failure. Scratch such as the MMseqs2 tmp dir can be very large, and the
    script's own cleanup at the end never runs once `set -e` exits.
    """
    remove = f"; rm -rf {cleanup}" if cleanup else ""
    status = f"{remote_job_path}/status.txt"
    return (
        "set -eo pipefail\n"
        "record_end() {\n"
        f'  echo "Job ended: $(date)${{2:+ ($2)}}" >> {status}\n'
        f'  echo "ENDED_EPOCH=$(date +%s)" >> {status}\n'
        f'  echo "$1" >> {status}\n'
        "}\n"
        # `|| true` lets the cleanup run even if status.txt can't be
        # written, for example because the disk is full.
        f"trap 'record_end FAILED || true{remove}' ERR\n"
        f'echo "Job started: $(date)" > {status}\n'
        f'echo "STARTED_EPOCH=$(date +%s)" >> {status}\n'
        f"echo RUNNING >> {status}\n"
    )


# Per-process lock guarding `~/.beak/jobs.json`. Multiple worker threads
# (status polls, submits, pulls) all read-modify-write this file; without
# serialization two writers could clobber each other's updates. Module-
# level + RLock so an outer mutate-style helper can call the same db
# inside the same thread without deadlocking.
_JOB_DB_LOCK = threading.RLock()
# Serialise writers to `~/beak_projects/.index.json`. Without it, two
# threads racing `_update_projects_index` can both stage `.tmp` against
# the same path: thread A's `os.replace` succeeds, thread B's then
# raises `FileNotFoundError` (its tmp got renamed out from under it),
# or one writer's open-truncate clobbers the other's in-flight stage.
_PROJECTS_INDEX_LOCK = threading.RLock()


def _tail_lines(text: str, n: int) -> str:
    """Return the last `n` non-empty lines of `text`, joined with newlines.

    Used to keep RuntimeError messages from Docker failures readable —
    a full `docker compose build` log can be hundreds of lines, and
    raising a 20KB exception text into the TUI breaks the modal.
    """
    if not text:
        return ""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    return "\n".join(lines[-n:])


def _parse_load_probe(loadavg_out, nproc_out, mem_out, gpu_out):
    """Parse raw stdout of the server-load probes into a dict.

    Pure (no I/O) so it is unit-testable. Any field whose probe failed or
    was unparseable is omitted rather than guessed. Expected inputs:
      loadavg_out : contents of /proc/loadavg ("0.5 0.4 0.3 1/23 456")
      nproc_out   : `nproc` output ("8")
      mem_out     : `free -m` Mem row reduced to "<total> <available>"
      gpu_out     : `nvidia-smi` CSV rows "util, mem_used, mem_total"
    """
    load = {}

    fields = (loadavg_out or '').split()
    if len(fields) >= 3:
        try:
            load['load_1m'] = float(fields[0])
            load['load_5m'] = float(fields[1])
            load['load_15m'] = float(fields[2])
        except ValueError:
            pass

    nproc = (nproc_out or '').strip()
    if nproc.isdigit():
        load['n_cpus'] = int(nproc)
        if load.get('load_1m') is not None and load['n_cpus']:
            load['load_per_cpu'] = round(load['load_1m'] / load['n_cpus'], 2)

    mem = (mem_out or '').split()
    if len(mem) >= 2 and mem[0].isdigit() and mem[1].isdigit():
        load['mem_total_mb'] = int(mem[0])
        load['mem_available_mb'] = int(mem[1])

    gpus = []
    for line in (gpu_out or '').strip().splitlines():
        cells = [c.strip() for c in line.split(',')]
        if len(cells) == 3 and all(c.replace('.', '', 1).isdigit() for c in cells):
            gpus.append({
                'util_pct': float(cells[0]),
                'mem_used_mb': int(float(cells[1])),
                'mem_total_mb': int(float(cells[2])),
            })
    if gpus:
        load['gpus'] = gpus

    return load


INDEX_STATES = frozenset({'present', 'absent', 'incomplete'})
DB_STATES = frozenset({'ready', 'fasta', 'incomplete', 'empty'})


def _int_or_none(s: str) -> Optional[int]:
    s = s.strip()
    return int(s) if s.isdigit() else None


def _parse_db_probe(stdout: str) -> Dict[str, Dict]:
    """Parse the tab-separated database probe emitted by probe_databases().

    Each row is `<alias>\\t<found>\\t<has_taxonomy>`, optionally followed by
    `\\t<db_mtime>\\t<index>\\t<index_mtime>\\t<index_bytes>` and then
    `\\t<state>`. The two flags are "1"/"0", mtimes are epoch seconds,
    `index` is one of INDEX_STATES and `state` one of DB_STATES. Empty
    numeric fields mean "unknown" and parse to None.

    Pure (no I/O) so it is unit-testable. A malformed row is skipped rather
    than guessed at — a missing alias reads as "not probed" downstream,
    which is safer than reporting a database as present.

    `index_stale` is True when the database is newer than its precomputed
    MMseqs2 index, which then needs rebuilding (`mmseqs createindex`).
    `usable` is True only when MMseqs2 has the files it needs to search the
    database, and None when that wasn't probed.
    """
    entries = {}
    for line in (stdout or '').splitlines():
        # Only strip the line ending: trailing fields may legitimately be
        # empty, and strip() would eat their tab separators.
        fields = line.rstrip('\r\n').split('\t')
        if len(fields) not in (3, 7, 8):
            continue
        alias, found, has_tax = fields[:3]
        if not alias.strip():
            continue
        entry = {'found': found == '1', 'has_taxonomy': has_tax == '1'}
        if len(fields) >= 7:
            db_mtime, index, index_mtime, index_bytes = fields[3:7]
            index = index.strip()
            entry['db_mtime'] = _int_or_none(db_mtime)
            entry['index'] = index if index in INDEX_STATES else None
            entry['index_mtime'] = _int_or_none(index_mtime)
            entry['index_size'] = _int_or_none(index_bytes)
            entry['index_stale'] = (
                entry['index'] == 'present'
                and entry['db_mtime'] is not None
                and entry['index_mtime'] is not None
                and entry['db_mtime'] > entry['index_mtime']
            )
        if len(fields) == 8:
            state = fields[7].strip()
            entry['state'] = state if state in DB_STATES else None
            entry['usable'] = entry['state'] == 'ready'
        entries[alias.strip()] = entry
    return entries


# Shell function run once per alias by probe_databases(): emits one
# 8-field row for _parse_db_probe(). `mmseqs createindex <db>` writes
# `<db>.idx` (or `<db>.idx.0`, `.1`, … when split), `<db>.idx.index`, and
# `<db>.idx.dbtype` last, so the dbtype file marks a finished build and its
# mtime is the date of indexing. Index files without it are a build in
# progress or an abandoned one. Sizes come from `stat` on the handful of
# index files, never `du` on the database directory.
#
# `<db>.dbtype` and `<db>.index` are what make `<db>` an MMseqs2 database. A
# file with neither, starting with `>`, is a FASTA that was never converted;
# anything else without them is an interrupted build. An empty `<db>.index`
# means the database holds no sequences.
_DB_PROBE_FN = (
    '_bkdb() { d=$2; f=0; [ -e "$d" ] && f=1; '
    't=0; [ -e "${d}_taxonomy" ] && t=1; '
    'dm=$(stat -c %Y "$d" 2>/dev/null); s=absent; im=; sz=; '
    'if [ -e "$d.idx.dbtype" ] && [ -e "$d.idx.index" ] '
    '&& { [ -e "$d.idx" ] || [ -e "$d.idx.0" ]; }; then '
    's=present; im=$(stat -c %Y "$d.idx.dbtype" 2>/dev/null); '
    'elif ls -d "$d".idx* >/dev/null 2>&1; then s=incomplete; fi; '
    'if [ "$s" != absent ]; then '
    "sz=$(stat -c %s \"$d\".idx* 2>/dev/null | awk '{s+=$1} END {print s}'); fi; "
    'u=; if [ "$f" = 1 ]; then u=incomplete; '
    'if [ -e "$d.dbtype" ] && [ -e "$d.index" ]; then '
    'u=empty; [ -s "$d.index" ] && u=ready; '
    'elif [ ! -e "$d.dbtype" ] && [ ! -e "$d.index" ] '
    '&& [ "$(head -c 1 "$d" 2>/dev/null)" = ">" ]; then u=fasta; fi; fi; '
    "printf '%s\\t%s\\t%s\\t%s\\t%s\\t%s\\t%s\\t%s\\n' "
    '"$1" "$f" "$t" "$dm" "$s" "$im" "$sz" "$u"; }'
)


class RemoteJobManager:
    """Base class for remote job management.

    Subclasses should define:
        JOB_TYPE: str - job type identifier (e.g., 'search', 'taxonomy')
        LOG_FILE: str - name of the log file (e.g., 'mmseqs.log')
        LOG_OPERATIONS: list - keyword/label pairs for progress parsing
        AVAILABLE_DBS: dict - database alias -> filename mapping (optional)
        NUCLEOTIDE_DBS: frozenset - aliases in AVAILABLE_DBS holding
            nucleotide rather than protein sequences (optional)
    """

    # Subclass overrides
    JOB_TYPE = 'unknown'
    LOG_FILE = 'job.log'
    LOG_OPERATIONS = []
    AVAILABLE_DBS = {}
    NUCLEOTIDE_DBS = frozenset()

    LOCAL_PROJECTS_DIR = Path.home() / "beak_projects"
    DB_BASE_PATH = "/srv/protein_sequence_databases"

    def __init__(self, host: Optional[str] = None, user: Optional[str] = None,
                 key_path: Optional[str] = None, remote_job_dir: Optional[str] = None,
                 connection: Optional[Connection] = None):
        if connection is not None:
            self.conn = connection
        else:
            # Fall back to config defaults for missing parameters
            from ..config import get_default_connection
            defaults = get_default_connection()
            host = host or defaults.get('host')
            user = user or defaults.get('user')
            key_path = key_path or defaults.get('key_path')
            remote_job_dir = remote_job_dir or defaults.get('remote_job_dir')

            if not host or not user:
                raise ValueError(
                    "host and user are required. Provide them as arguments or "
                    "configure defaults with: beak config init"
                )

            if key_path is None:
                key_path = self._find_ssh_key()

            from .session import _no_stdin_config
            self.conn = Connection(
                host=host,
                user=user,
                connect_timeout=10,
                connect_kwargs={"key_filename": str(Path(key_path).expanduser())},
                config=_no_stdin_config(),
            )

        # Default remote job directory
        if remote_job_dir is None:
            remote_job_dir = "~/beak_jobs"

        # Expand tilde in remote path for SFTP compatibility
        if remote_job_dir.startswith('~'):
            try:
                result = self.conn.run('echo $HOME', hide=True)
            except Exception as e:
                raise ConnectionError(
                    f"Could not connect to {self.conn.host}: {e}"
                ) from e
            remote_job_dir = result.stdout.strip() + remote_job_dir[1:]

        self.remote_job_dir = remote_job_dir
        self.local_job_db = Path.home() / ".beak" / "jobs.json"

        # Setup
        self._setup_remote_dir()
        self._setup_local_db()
        self._setup_projects_dir()

    # ── SSH key detection ───────────────────────────────────────────

    def _find_ssh_key(self) -> str:
        """Auto-detect SSH key from common locations"""
        ssh_dir = Path.home() / ".ssh"
        key_names = ['id_ed25519', 'id_rsa', 'id_ecdsa']

        for key_name in key_names:
            key_path = ssh_dir / key_name
            if key_path.exists():
                return str(key_path)

        raise FileNotFoundError(
            f"No SSH key found in {ssh_dir}. "
            f"Please generate one with: ssh-keygen -t ed25519 "
            f"or specify key_path explicitly."
        )

    # ── Setup helpers ───────────────────────────────────────────────

    def _setup_remote_dir(self):
        """Ensure remote job directory exists"""
        self.conn.run(f'mkdir -p {self.remote_job_dir}', hide=True)

    def _setup_local_db(self):
        """Setup local job tracking database"""
        self.local_job_db.parent.mkdir(parents=True, exist_ok=True)
        if not self.local_job_db.exists():
            self._save_job_db({})

    def _setup_projects_dir(self):
        """Setup local projects directory with index"""
        self.LOCAL_PROJECTS_DIR.mkdir(exist_ok=True)
        index_file = self.LOCAL_PROJECTS_DIR / ".index.json"
        if not index_file.exists():
            index_file.write_text(json.dumps({}, indent=2))

    # ── Remote environment verification ───────────────────────────

    # Tools grouped by what needs them
    REQUIRED_TOOLS = {
        'mmseqs':  {'needed_by': 'search, taxonomy', 'install': 'https://github.com/soedinglab/MMseqs2'},
        'python3': {'needed_by': 'pipelines (filtering)', 'install': 'apt install python3'},
    }
    OPTIONAL_TOOLS = {
        'clustalo': {'needed_by': 'align (clustalo)', 'install': 'http://www.clustal.org/omega/'},
        'mafft':    {'needed_by': 'align (mafft)', 'install': 'https://mafft.cbrc.jp/alignment/software/'},
        'muscle':   {'needed_by': 'align (muscle)', 'install': 'https://github.com/rcedgar/muscle'},
        'iqtree2':  {'needed_by': 'tree', 'install': 'http://www.iqtree.org/'},
        'iqtree':   {'needed_by': 'tree (fallback)', 'install': 'http://www.iqtree.org/'},
        'docker':   {'needed_by': 'embeddings', 'install': 'https://docs.docker.com/engine/install/'},
        'seqkit':   {'needed_by': 'sequence filtering (optional)', 'install': 'https://bioinf.shenwei.me/seqkit/'},
        'hmmscan':  {'needed_by': 'pfam (domain search)', 'install': 'http://hmmer.org/'},
        'hmmpress': {'needed_by': 'pfam (database setup)', 'install': 'http://hmmer.org/'},
    }

    # Tool → functional category, used to group the `doctor` table. Lives next
    # to the tool tables so a new tool gets categorized at the same time it
    # gets a version probe. Anything unlisted falls back to 'other' rather
    # than being dropped from the report.
    TOOL_CATEGORIES = {
        'mmseqs':   'search',
        'clustalo': 'align',
        'mafft':    'align',
        'muscle':   'align',
        'iqtree2':  'tree',
        'iqtree':   'tree',
        'hmmscan':  'profile',
        'hmmpress': 'profile',
        'docker':   'embeddings',
        'python3':  'utility',
        'seqkit':   'utility',
    }

    # Per-tool version probes: (shell command, regex with one capture group).
    # Several of these tools either don't accept `--version` (muscle, hmmscan,
    # hmmpress) or print a banner instead of a clean version string (mmseqs,
    # iqtree2, docker), so a single `<tool> --version` probe produces garbage
    # in the doctor table. The regex extracts just the version token; if it
    # doesn't match, we fall back to the first line of stdout.
    VERSION_PROBES = {
        'mmseqs':   ('mmseqs version 2>&1 | head -1',                r'(\S+)'),
        'python3':  ('python3 --version 2>&1',                       r'Python\s+(\S+)'),
        'clustalo': ('clustalo --version 2>&1',                      r'(\S+)'),
        'mafft':    ('mafft --version 2>&1 | head -1',               r'v?(\d[\w.]*)'),
        'muscle':   ('muscle 2>&1 | head -1',                        r'(?i)muscle\s+v?(\S+)'),
        'iqtree2':  ('iqtree2 --version 2>&1 | head -1',             r'version\s+(\S+)'),
        'iqtree':   ('iqtree --version 2>&1 | head -1',              r'version\s+(\S+)'),
        'docker':   ('docker --version 2>&1',                        r'version\s+([\w.]+)'),
        'seqkit':   ('seqkit version 2>&1',                          r'v?(\d[\w.]*)'),
        'hmmscan':  ("hmmscan -h 2>&1 | grep -m1 '^# HMMER'",        r'HMMER\s+(\S+)'),
        'hmmpress': ("hmmpress -h 2>&1 | grep -m1 '^# HMMER'",       r'HMMER\s+(\S+)'),
    }

    def _probe_tool_version(self, tool: str) -> Optional[str]:
        """Run the version probe for `tool` and return a clean version string.

        Returns None if the tool isn't on PATH. Returns an empty string if
        the tool exists but we can't extract a usable version (so callers
        can still report it as found)."""
        exists = self.conn.run(f'command -v {tool}', hide=True, warn=True, timeout=5)
        if not exists.ok:
            return None

        probe = self.VERSION_PROBES.get(tool)
        if probe is None:
            cmd, pattern = f'{tool} --version 2>&1 | head -1', r'(\S+\.\S+)'
        else:
            cmd, pattern = probe

        # Wrap the probe in a subshell with stdin from /dev/null. Some tools
        # (notably `muscle 5` when invoked with no arguments) read FASTA from
        # stdin and will hang forever waiting for input otherwise. The
        # client-side `timeout` is a belt-and-braces guard so a future
        # misbehaving probe can't wedge `beak doctor`.
        safe_cmd = f'( {cmd} ) < /dev/null'
        try:
            result = self.conn.run(safe_cmd, hide=True, warn=True, timeout=10)
        except Exception:
            return ''

        text = (result.stdout or '').strip()
        if not text:
            return ''

        m = re.search(pattern, text)
        if m:
            version = m.group(1)
        else:
            # Fall back to the first line, but keep it short so the table
            # stays readable.
            version = text.split('\n')[0][:40]

        # Some tools (e.g. mmseqs built from source) report a full git SHA
        # as their version string. Shorten any pure-hex token of >=12 chars
        # to a git-style 7-char short SHA so the column stays scannable.
        if re.fullmatch(r'[0-9a-fA-F]{12,}', version):
            version = version[:7]
        return version

    def _db_entry_skeleton(self) -> Dict[str, Dict]:
        """Every known database alias, resolved to a path, assumed absent.

        The pessimistic default matters: callers that can't probe (no
        database directory at all) still get a complete, correctly
        categorized listing instead of an empty one.
        """
        return {
            alias: {
                'name': name,
                'path': f"{self.DB_BASE_PATH}/{name}",
                'found': False,
                'has_taxonomy': False,
                # Filled in by the probe; None means "not probed".
                'db_mtime': None,
                'index': None,
                'index_mtime': None,
                'index_size': None,
                'index_stale': None,
                'state': None,
                'usable': None,
                # MMseqs2 taxonomy needs a `<db>_taxonomy` sidecar, so
                # taxonomy-capability is a property of the sequence db
                # rather than a separate category of database.
                'molecule': ('nucleotide' if alias in self.NUCLEOTIDE_DBS
                             else 'protein'),
            }
            for alias, name in self.AVAILABLE_DBS.items()
        }

    def probe_databases(self) -> Dict[str, Dict]:
        """Resolve every alias in AVAILABLE_DBS against the remote filesystem.

        One SSH round trip for the whole alias list, and deliberately no
        `du -sh`: sizing a multi-terabyte MMseqs2 database directory means
        walking it, which is why `beak databases` (which does pay that cost)
        is a separate command and `doctor` stays fast.

        Returns {alias: {name, path, found, has_taxonomy, molecule, db_mtime,
        index, index_mtime, index_size, index_stale, state, usable}}; see
        _parse_db_probe for the index and state fields. Every alias is
        present in the result; `found` is False for both "absent" and "probe
        failed", so a caller never mistakes silence for presence.
        """

        entries = self._db_entry_skeleton()
        if not entries:
            return entries

        probes = [_DB_PROBE_FN]
        for alias, info in entries.items():
            probes.append(
                f"_bkdb {shlex.quote(alias)} {shlex.quote(info['path'])}")

        result = self.conn.run('; '.join(probes), hide=True, warn=True)
        for alias, probed in _parse_db_probe(
                result.stdout if result.ok else '').items():
            if alias in entries:
                entries[alias].update(probed)
        return entries

    def verify_remote(self, verbose: bool = True) -> Dict:
        """
        Check which tools and databases are available on the remote server.

        Args:
            verbose: Print results as they're checked

        Returns:
            Dict with 'tools' and 'databases' status information
        """
        results = {'tools': {}, 'databases': {}, 'ok': True}

        all_tools = {**self.REQUIRED_TOOLS, **self.OPTIONAL_TOOLS}

        if verbose:
            print(f"Checking remote environment on {self.conn.host}...")
            print()

        # Check tools
        for tool, info in all_tools.items():
            required = tool in self.REQUIRED_TOOLS
            version = self._probe_tool_version(tool)
            found = version is not None

            results['tools'][tool] = {
                'found': found,
                'required': required,
                'version': version or None,
                'needed_by': info['needed_by'],
                'install': info['install'],
                'category': self.TOOL_CATEGORIES.get(tool, 'other'),
            }

            if verbose:
                tag = 'required' if required else 'optional'
                if found:
                    ver = results['tools'][tool]['version'] or ''
                    if ver:
                        ver = f" ({ver})"
                    print(f"  ✓ {tool}{ver}")
                else:
                    marker = '✗' if required else '○'
                    print(f"  {marker} {tool} — not found [{tag}, {info['needed_by']}]")

            if required and not found:
                results['ok'] = False

        # Check database directory
        if verbose:
            print()
        db_check = self.conn.run(
            f'[ -d {self.DB_BASE_PATH} ] && echo "EXISTS" || echo "NOT_FOUND"',
            hide=True, warn=True
        )
        db_dir_exists = db_check.stdout.strip() == 'EXISTS'

        if db_dir_exists:
            ls_result = self.conn.run(
                f'ls {self.DB_BASE_PATH}/ 2>/dev/null | head -20',
                hide=True, warn=True
            )
            db_names = [d for d in ls_result.stdout.strip().split('\n') if d]
            entries = self.probe_databases()
            results['databases'] = {
                'path': self.DB_BASE_PATH,
                'exists': True,
                # `count`/`names` are raw directory entries, truncated by the
                # `head` above — an MMseqs2 db contributes several files
                # (`.index`, `.dbtype`, `_h`, …), so this is NOT a count of
                # usable databases. Use `entries` for that.
                'count': len(db_names),
                'names': db_names,
                'entries': entries,
                'known_found': sum(1 for e in entries.values() if e['found']),
            }
            if verbose:
                print(f"  ✓ Database directory: {self.DB_BASE_PATH} "
                      f"({results['databases']['known_found']} of "
                      f"{len(entries)} known databases)")
        else:
            results['databases'] = {
                'path': self.DB_BASE_PATH,
                'exists': False,
                'count': 0,
                'names': [],
                # No directory to probe — list the aliases as absent rather
                # than reporting nothing at all.
                'entries': self._db_entry_skeleton(),
                'known_found': 0,
            }
            results['ok'] = False
            if verbose:
                print(f"  ✗ Database directory not found: {self.DB_BASE_PATH}")

        # Check disk space
        disk_result = self.conn.run(
            f'df -h {self.remote_job_dir} 2>/dev/null | tail -1',
            hide=True, warn=True
        )
        if disk_result.ok and disk_result.stdout.strip():
            parts = disk_result.stdout.strip().split()
            if len(parts) >= 4:
                results['disk'] = {
                    'total': parts[1],
                    'used': parts[2],
                    'available': parts[3],
                    # df -h column 5 is "Use%" (e.g. "86%"); may be absent
                    # on some BusyBox builds, so be defensive.
                    'used_pct': parts[4] if len(parts) >= 5 else None,
                }
                if verbose:
                    print(f"  ✓ Disk space: {parts[3]} available")

        # Server load. Per-job CPU is already thread-capped, so this exists
        # to let a caller gauge job *count* and other users' load (which the
        # local job db can't see) before fanning out more jobs. The parsing
        # is factored into _parse_load_probe() so it can be tested without SSH.
        def _out(cmd):
            r = self.conn.run(cmd, hide=True, warn=True)
            return r.stdout if r.ok else ''

        load = _parse_load_probe(
            _out('cat /proc/loadavg 2>/dev/null'),
            _out('nproc 2>/dev/null'),
            _out("free -m 2>/dev/null | awk '/^Mem:/{print $2, $NF}'"),
            _out('nvidia-smi --query-gpu=utilization.gpu,memory.used,'
                 'memory.total --format=csv,noheader,nounits 2>/dev/null'),
        )
        if load:
            results['load'] = load
            if verbose and load.get('load_per_cpu') is not None:
                print(f"  Load: {load['load_1m']} "
                      f"({load['load_per_cpu']}/cpu over {load['n_cpus']} cpus)")

        if verbose:
            print()
            if results['ok']:
                print("All required tools found.")
            else:
                missing = [t for t, s in results['tools'].items()
                           if s['required'] and not s['found']]
                if missing:
                    print(f"Missing required tools: {', '.join(missing)}")
                    print("Install them on the remote server before submitting jobs.")

        return results

    # ── Job database ────────────────────────────────────────────────

    def _load_job_db(self) -> Dict:
        """Load local job database, tolerating a partially-written file.

        A SIGKILL or disk-full mid-`_save_job_db` could leave the file
        truncated. We DO NOT silently treat a corrupt non-empty file
        as "no jobs yet" — that would let the next write clobber a
        recoverable file with `{}`. Instead, on parse failure of a
        non-empty file, we (a) preserve the corrupt bytes by renaming
        them to `<file>.corrupt-<ts>` for forensic recovery, (b) try a
        sibling `<file>.bak` if one exists, and only then (c) fall
        back to an empty dict. Truly missing / zero-byte files are
        still treated as "no jobs yet" — that's the legitimate
        first-run state.
        """
        with _JOB_DB_LOCK:
            return self._load_job_db_locked()

    def _load_job_db_locked(self) -> Dict:
        path = self.local_job_db
        try:
            with open(path, 'r') as f:
                raw = f.read()
        except FileNotFoundError:
            return {}
        if not raw.strip():
            return {}
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            pass
        # Non-empty but un-parseable. Quarantine the corrupt file so a
        # subsequent _save_job_db can't overwrite the recoverable bytes,
        # then try the .bak sibling (written by _save_job_db before
        # replace), then give up to an empty dict as a last resort.
        self._quarantine(path, "corrupt")
        bak = path.with_suffix(path.suffix + '.bak')
        if bak.exists():
            try:
                with open(bak, 'r') as f:
                    raw_bak = f.read()
                if raw_bak.strip():
                    try:
                        db = json.loads(raw_bak)
                    except json.JSONDecodeError:
                        # The backup itself is corrupt — quarantine it
                        # too so the next save doesn't overwrite, and
                        # fall through to the empty-dict warning. The
                        # earlier code silently lost the .bak bytes here.
                        self._quarantine(bak, "bak-corrupt")
                    else:
                        print(f"✓ Recovered {len(db)} job(s) from {bak.name}")
                        return db
            except OSError:
                pass
        print(
            "⚠ No usable job db backup found — starting fresh. Any "
            "preserved *.corrupt-* / *.bak-corrupt-* files are intact "
            "for forensic recovery."
        )
        return {}

    @staticmethod
    def _quarantine(path: Path, kind: str) -> None:
        """Rename a corrupt file out of the way without ever overwriting.

        `int(time.time())` had 1-second resolution — two corruptions in
        the same wall-second would collide and `os.replace` would
        silently overwrite the first quarantine, losing the original
        evidence. We use nanoseconds plus an incrementing suffix as a
        belt-and-braces guarantee that no two quarantines ever map to
        the same filename, even on filesystems that round mtimes.
        """
        try:
            import time as _time
            base = path.with_suffix(path.suffix + f'.{kind}-{_time.time_ns()}')
            target = base
            i = 0
            while target.exists():
                i += 1
                target = base.with_name(base.name + f'.{i}')
            # `os.rename` (not `os.replace`) so a residual collision
            # raises rather than silently clobbering.
            os.rename(path, target)
            print(
                f"⚠ {path.name} was {kind} — preserved at {target.name}"
            )
        except OSError as e:
            # Last resort: log to stderr so the user at least knows the
            # file was unrecoverable. We do NOT swallow silently — the
            # caller's "starting fresh" warning would otherwise look
            # like a clean state when it isn't.
            import sys as _sys
            print(
                f"⚠ Failed to quarantine {path.name} ({kind}): {e}",
                file=_sys.stderr,
            )

    def _save_job_db(self, db: Dict):
        """Save local job database via temp + atomic rename.

        Without this, two workers writing the file simultaneously could
        interleave their writes (last-writer-wins, lost updates), and a
        crash mid-write would corrupt jobs.json. The lock + tmp+replace
        pattern eliminates both classes of bug — readers always see a
        complete file, writers never lose updates.

        Before each replace we copy the current file to `<file>.bak`
        so the recovery path in `_load_job_db_locked` has something to
        fall back to if a writer crashes mid-rename on a system where
        replace isn't atomic against power loss.
        """
        with _JOB_DB_LOCK:
            path = self.local_job_db
            if path.exists():
                try:
                    bak = path.with_suffix(path.suffix + '.bak')
                    import shutil
                    shutil.copy2(path, bak)
                except OSError:
                    pass
            tmp = path.with_suffix(path.suffix + '.tmp')
            with open(tmp, 'w') as f:
                json.dump(db, f, indent=2)
                f.flush()
                try:
                    os.fsync(f.fileno())
                except OSError:
                    pass
            os.replace(tmp, path)

    @contextmanager
    def _mutate_job_db(self):
        """Atomic read-modify-write of the job database.

            with self._mutate_job_db() as db:
                db[job_id]['status'] = 'COMPLETED'

        Holds `_JOB_DB_LOCK` for the whole block so no other writer can
        race a stale read with a fresh write.
        """
        with _JOB_DB_LOCK:
            db = self._load_job_db()
            yield db
            self._save_job_db(db)

    def _write_temp_script(self, content: str) -> str:
        """Write script to temporary file and return path"""
        import tempfile
        tmp = tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.sh')
        tmp.write(content)
        tmp.close()
        return tmp.name

    # ── Project management ──────────────────────────────────────────

    def _get_projects_index(self) -> Dict:
        """Load projects index"""
        index_file = self.LOCAL_PROJECTS_DIR / ".index.json"
        if not index_file.exists():
            return {}
        with open(index_file) as f:
            return json.load(f)

    def _update_projects_index(self, job_id: str, project_dir: Path,
                            job_type: str, name: str):
        """Add/update project in index"""
        index_file = self.LOCAL_PROJECTS_DIR / ".index.json"
        # Atomic write: tmp + fsync + replace inside _PROJECTS_INDEX_LOCK.
        # The lock serializes read-modify-write so a second writer can't
        # race a stale read with a fresh write; the tmp+replace makes the
        # individual write torn-state-free. Mirrors `_save_job_db`.
        with _PROJECTS_INDEX_LOCK:
            index = self._get_projects_index()
            index[job_id] = {
                'project_dir': str(project_dir),
                'job_type': job_type,
                'name': name,
                'created': datetime.now().isoformat()
            }
            tmp = index_file.with_suffix(index_file.suffix + '.tmp')
            with open(tmp, 'w') as f:
                json.dump(index, f, indent=2)
                f.flush()
                try:
                    os.fsync(f.fileno())
                except OSError:
                    pass
            os.replace(tmp, index_file)

    def create_project(self, job_id: str, job_type: str,
                    name: Optional[str] = None,
                    query_file: Optional[str] = None) -> Path:
        """Create local project directory"""
        if name:
            safe_name = "".join(
                c if c.isalnum() or c in '-_' else '_'
                for c in name.lower().replace(' ', '_')
            )
            project_name = f"{safe_name}_{job_id}"
        else:
            project_name = f"{job_type}_{job_id}"

        self.LOCAL_PROJECTS_DIR.mkdir(parents=True, exist_ok=True)

        project_dir = self.LOCAL_PROJECTS_DIR / project_name
        project_dir.mkdir(exist_ok=True)

        metadata = {
            'job_id': job_id,
            'job_type': job_type,
            'name': name or project_name,
            'created': datetime.now().isoformat()
        }

        # Atomic write: tmp + fsync + replace. Project metadata is
        # read on every project list/open, so a corrupt write breaks
        # the project for the user with no way to recover via the UI.
        meta_path = project_dir / ".metadata.json"
        meta_tmp = meta_path.with_suffix(meta_path.suffix + '.tmp')
        with open(meta_tmp, 'w') as f:
            json.dump(metadata, f, indent=2)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        os.replace(meta_tmp, meta_path)

        if query_file:
            shutil.copy2(query_file, project_dir / "input.fasta")

        self._update_projects_index(job_id, project_dir, job_type, name or project_name)
        return project_dir

    def get_project_dir(self, job_id: str) -> Optional[Path]:
        """Get project directory for a job ID"""
        index = self._get_projects_index()
        if job_id in index:
            return Path(index[job_id]['project_dir'])
        return None

    def list_projects(self) -> pd.DataFrame:
        """List all local projects"""
        index = self._get_projects_index()

        if not index:
            return pd.DataFrame(columns=['job_id', 'name', 'type', 'created', 'size_mb'])

        projects = []
        for job_id, info in index.items():
            project_dir = Path(info['project_dir'])

            if project_dir.exists():
                size = sum(f.stat().st_size for f in project_dir.rglob('*') if f.is_file())
                size_mb = size / (1024 * 1024)
            else:
                size_mb = 0

            projects.append({
                'job_id': job_id,
                'name': info['name'],
                'type': info['job_type'],
                'created': info['created'],
                'size_mb': f"{size_mb:.1f}"
            })

        df = pd.DataFrame(projects)
        return df.sort_values('created', ascending=False)

    def delete_project(self, job_id: str, confirm: bool = True):
        """Delete a local project"""
        project_dir = self.get_project_dir(job_id)

        if not project_dir:
            raise ValueError(f"Project {job_id} not found")

        if confirm:
            response = input(f"Delete project {project_dir.name}? [y/N]: ")
            if response.lower() != 'y':
                print("Cancelled")
                return

        if project_dir.exists():
            shutil.rmtree(project_dir)

        index = self._get_projects_index()
        if job_id in index:
            del index[job_id]
            index_file = self.LOCAL_PROJECTS_DIR / ".index.json"
            with open(index_file, 'w') as f:
                json.dump(index, f, indent=2)

        job_db = self._load_job_db()
        if job_id in job_db:
            del job_db[job_id]
            self._save_job_db(job_db)

        print(f"✓ Deleted project {job_id}")

    # ── Database resolution (shared by search/taxonomy) ─────────────

    def _resolve_database(self, database: str) -> str:
        """Resolve database alias to full path"""
        if database in self.AVAILABLE_DBS:
            db_file = self.AVAILABLE_DBS[database]
            return f"{self.DB_BASE_PATH}/{db_file}"

        if database.startswith('/'):
            return database

        return f"{self.DB_BASE_PATH}/{database}"

    # ── Status checking ─────────────────────────────────────────────

    # Seconds after submission with no status.txt and no live PID before we
    # assume the submission script died before it could write anything.
    _LAUNCH_GRACE_SECONDS = 60

    def _infer_status(self, job_info: Dict, is_running: bool,
                      status_lines: list) -> str:
        """Classify a job based on remote state.

        Order matters here. The submit script appends to status.txt
        (`echo X >> status.txt`), so a finished job's file looks like
        `Job started: ... \n RUNNING \n COMPLETED`. We have to check
        terminal markers (COMPLETED / FAILED / CANCELLED) first, since
        the literal string `RUNNING` is *always* present once the
        script started.

        The other subtle case: a job whose script was kill -9'd, OOM'd,
        or interrupted by a server reboot leaves status.txt at
        `... RUNNING` forever — no terminal marker ever gets written.
        Combined with a dead PID, that's a crashed job, not a live one.
        We surface it as FAILED past the launch grace window so the UI
        offers a Clear path instead of pretending it's still in flight.
        """
        # Terminal states win unambiguously.
        if 'COMPLETED' in status_lines:
            return 'COMPLETED'
        if 'FAILED' in status_lines:
            return 'FAILED'
        if 'CANCELLED' in status_lines:
            return 'CANCELLED'

        # Live PID → genuinely running, regardless of what status.txt says.
        if is_running:
            return 'RUNNING'

        # PID dead, no terminal marker. Two sub-cases handled together:
        # (a) status.txt has RUNNING but no terminal marker → script
        #     crashed mid-run.
        # (b) status.txt is missing entirely → submit script died
        #     before it could write anything.
        # In both cases, past the launch grace window we surface FAILED
        # so the user can clear the lingering job. Within the grace
        # window we keep it as SUBMITTED — the script may still be
        # spinning up.
        submitted_at_str = job_info.get('submitted_at')
        if submitted_at_str:
            try:
                submitted_at = datetime.fromisoformat(submitted_at_str)
                age = (datetime.now() - submitted_at).total_seconds()
                if age > self._LAUNCH_GRACE_SECONDS:
                    return 'FAILED'
            except ValueError:
                pass
        return 'SUBMITTED'

    # States a job never leaves.
    _TERMINAL_STATES = ('COMPLETED', 'FAILED', 'CANCELLED')

    # Longest wait for the server to answer a short command.
    _REPLY_TIMEOUT_SECONDS = 60

    def _with_deadline(self, action, seconds: float):
        """Return action(), raising ConnectionError if it takes too long.

        After a laptop sleeps, its SSH connection can look open but never
        answer. Fabric's own `timeout` starts only once a channel is open,
        and opening one is where such a connection hangs, so the limit here
        covers the whole call.
        """
        from invoke.exceptions import ThreadException

        self.conn.open()  # has its own time limits
        outcome = {}

        def run():
            try:
                outcome['result'] = action()
            except Exception as e:  # noqa: BLE001 — re-raised below
                outcome['error'] = e

        worker = threading.Thread(target=run, daemon=True)
        worker.start()
        worker.join(seconds)
        if worker.is_alive():
            self.conn.close()  # also releases the worker
            raise ConnectionError(f"no reply from the server in {seconds:g} s")
        error = outcome.get('error')
        if isinstance(error, ThreadException):  # a drop while reading output
            raise ConnectionError("the connection dropped") from error
        if error is not None:
            raise error
        return outcome['result']

    def _run_with_deadline(self, command: str):
        """Run a short remote command, raising ConnectionError on a drop."""
        result = self._with_deadline(
            lambda: self.conn.run(command, hide=True, warn=True),
            self._REPLY_TIMEOUT_SECONDS)
        if getattr(result, 'exited', 0) == -1:
            # paramiko's exit status when a connection ends mid-command
            raise ConnectionError("the connection dropped")
        return result

    @staticmethod
    def _pid_in_shell(job_info: Dict) -> str:
        """The job's process ID, as text for a remote shell command.

        A record has no pid if the connection dropped before the server's
        reply arrived. The start command also writes it to pid.txt.
        """
        return str(job_info.get('pid') or
                   f"$(cat {job_info['remote_path']}/pid.txt 2>/dev/null)")

    def _read_remote_state(self, job_info: Dict) -> tuple:
        """Return (is_running, status.txt lines) from one remote command.

        Raises ConnectionError unless the whole reply arrived. When SSH drops
        mid-command, paramiko reports exit status -1 with empty output, which
        otherwise looks the same as "the process is gone" and turned running
        jobs into FAILED. The process is checked before the file is read, so
        a job that ends in between is still seen with its final status.
        """
        command = (
            f'if ps -p "{self._pid_in_shell(job_info)}" -o pid= >/dev/null 2>&1; '
            "then echo BEAK_ALIVE; else echo BEAK_DEAD; fi; "
            f"cat {job_info['remote_path']}/status.txt 2>/dev/null "
            "|| echo NO_STATUS; echo BEAK_END"
        )
        result = self._run_with_deadline(command)
        lines = [line.strip() for line in result.stdout.splitlines()]
        # Anything before the first marker is login-shell output.
        start = next((i for i, line in enumerate(lines)
                      if line in ('BEAK_ALIVE', 'BEAK_DEAD')), None)
        if start is None or lines[-1] != 'BEAK_END':
            raise ConnectionError("the connection dropped during a status check")
        return lines[start] == 'BEAK_ALIVE', lines[start + 1:-1]

    @staticmethod
    def _parse_status_epochs(status_lines):
        """Return (started, ended) in unix seconds from status.txt.

        Job scripts write both on the server's clock, so the difference is
        the time the job ran for, whatever the local clock or time zone.
        Either is None if missing. The first ENDED_EPOCH counts: cancelling
        a job that has already finished appends a second one.
        """
        found = {}
        for line in status_lines:
            key, _, value = line.strip().partition('=')
            if key in ('STARTED_EPOCH', 'ENDED_EPOCH') and value.isdigit():
                found.setdefault(key, int(value))
        return found.get('STARTED_EPOCH'), found.get('ENDED_EPOCH')

    @classmethod
    def _compute_runtime(cls, job_info, status, status_lines) -> str:
        """Runtime to show for a job.

        A finished job's runtime comes only from the times its script
        recorded. Without both (a job from before they were recorded, or one
        killed outright) the end time isn't known, so this is 'unknown'.
        For any other job it is the time since submission.
        """
        if status in cls._TERMINAL_STATES:
            started, ended = cls._parse_status_epochs(status_lines)
            if started is None or ended is None or ended < started:
                return 'unknown'
            return str(timedelta(seconds=ended - started))
        submitted_at = datetime.fromisoformat(job_info['submitted_at'])
        return str(datetime.now() - submitted_at).split('.')[0]

    def status(self, job_id: str, verbose: bool = False) -> Dict:
        """
        Check job status

        Args:
            job_id: Job identifier
            verbose: If True, return detailed status with progress
        """
        if verbose:
            return self.detailed_status(job_id)

        job_db = self._load_job_db()

        if job_id not in job_db:
            return {'status': 'UNKNOWN', 'error': 'Job ID not found'}

        job_info = job_db[job_id]
        is_running, status_lines = self._read_remote_state(job_info)

        status = self._infer_status(job_info, is_running, status_lines)

        # Update local DB. Lock held only over the in-memory mutation
        # — not over the SSH round-trip above — so concurrent polls
        # don't serialize on each other's network latency.
        with self._mutate_job_db() as db:
            entry = db.get(job_id)
            if entry is not None:
                entry['status'] = status
                entry['last_checked'] = datetime.now().isoformat()

        runtime = self._compute_runtime(job_info, status, status_lines)

        return {
            'job_id': job_id,
            'name': job_info['name'],
            'status': status,
            'runtime': runtime,
            'job_type': job_info.get('job_type', self.JOB_TYPE)
        }

    def detailed_status(self, job_id: str) -> Dict:
        """Get detailed status with progress parsing and per-stage info"""
        job_db = self._load_job_db()

        if job_id not in job_db:
            return {'status': 'UNKNOWN', 'error': 'Job ID not found'}

        job_info = job_db[job_id]
        remote_path = job_info['remote_path']

        # Some jobs (Align) write to a per-algorithm log file rather
        # than the class-level LOG_FILE. Resolve it once and reuse for
        # both the progress parse and the "Latest log" tail.
        log_file = self._resolve_log_file(job_info)
        log_operations = self._resolve_log_operations(job_info)

        is_running, status_lines = self._read_remote_state(job_info)

        status = self._infer_status(job_info, is_running, status_lines)

        # Parse progress if running. Tools like Clustal Omega emit
        # progress lines using bare carriage returns (in-place
        # progress bars) rather than newlines; without `tr '\r' '\n'`
        # the entire run lands in `tail`'s output as a single huge
        # "line", and `re.search` for the counter then returns the
        # *first* match (1 out of 475) instead of the latest.
        progress = {}
        if status in ['RUNNING', 'SUBMITTED'] and log_file:
            log_result = self.conn.run(
                f"tail -n 200 {remote_path}/{log_file} 2>/dev/null "
                f"| tr '\\r' '\\n' "
                f'|| echo "No log file"',
                hide=True, warn=True,
            )
            progress = self._parse_log_progress(log_result.stdout, log_operations)

        # Build stages from LOG_OPERATIONS
        stages = []
        current_op = progress.get('current_operation')
        if log_operations:
            found_current = False
            for _keyword, label in log_operations:
                if label == current_op:
                    stages.append({'label': label, 'state': 'active'})
                    found_current = True
                elif found_current or current_op is None:
                    if status == 'COMPLETED':
                        stages.append({'label': label, 'state': 'done'})
                    else:
                        stages.append({'label': label, 'state': 'pending'})
                else:
                    stages.append({'label': label, 'state': 'done'})

        # Get last *informative* log line for running jobs.
        # MMseqs2 echoes its full parameter set near the top of each
        # subcommand invocation — lines like "Translation mode 0",
        # "Threads 8", "Min seq id 0.150" — which leak through a naive
        # tail and make the modal look stuck on parameter dumps. We pull
        # a wider window and pick the most recent line that actually
        # describes activity (anything with a colon, a fraction, or a
        # sentence-like form), falling back to the raw tail.
        last_log_line = None
        if status in ['RUNNING', 'SUBMITTED'] and log_file:
            # `tr '\r' '\n'` splits Clustal Omega's CR-driven in-place
            # progress bar back into one line per update, so the
            # informative-line picker can return just the most recent
            # frame rather than a 5KB blob of concatenated updates.
            log_tail = self.conn.run(
                f"tail -n 200 {remote_path}/{log_file} 2>/dev/null "
                f"| tr '\\r' '\\n' "
                r"| sed 's/\x1b\[[0-9;]*m//g' "
                r"| grep -v '^\s*$' "
                f"| tail -n 30",
                hide=True, warn=True,
            )
            last_log_line = self._pick_informative_log_line(log_tail.stdout)

        # Update local DB. Same locking discipline as `status()` —
        # lock only the in-memory mutation, not the SSH calls above.
        with self._mutate_job_db() as db:
            entry = db.get(job_id)
            if entry is not None:
                entry['status'] = status
                entry['last_checked'] = datetime.now().isoformat()

        runtime = self._compute_runtime(job_info, status, status_lines)

        return {
            'job_id': job_id,
            'name': job_info['name'],
            'status': status,
            'runtime': runtime,
            'job_type': job_info.get('job_type', self.JOB_TYPE),
            'database': job_info.get('database', ''),
            'preset': job_info.get('preset', ''),
            'stages': stages,
            'last_log_line': last_log_line,
            **progress
        }

    # ── Hooks for per-job log resolution ────────────────────────────

    def _resolve_log_file(self, job_info: Dict) -> str:
        """Return the log file for this specific job. Defaults to the
        class-level LOG_FILE; subclasses override when the file name
        depends on per-job parameters (e.g., Align picks `clustalo.log`
        / `mafft.log` / `muscle.log` from the chosen algorithm)."""
        return self.LOG_FILE

    def _resolve_log_operations(self, job_info: Dict) -> list:
        """Return the LOG_OPERATIONS list for this specific job. Same
        rationale as `_resolve_log_file` — Align ships a different stage
        list per algorithm."""
        return self.LOG_OPERATIONS

    def _parse_log_progress(self, log_content: str,
                            log_operations: Optional[list] = None) -> Dict:
        """Parse log file for progress information.

        `log_operations` is the keyword/label list to scan for the
        current stage. Defaults to `self.LOG_OPERATIONS` so existing
        callers (no extra arg) keep their behavior; the modal passes
        the per-job list resolved via `_resolve_log_operations`.
        """
        progress = {
            'current_step': None,
            'prefilter_step': None,
            'total_prefilter_steps': None,
            'align_step': None,
            'total_align_steps': None,
            'current_operation': None,
        }

        if not log_content or log_content == "No log file":
            return progress

        # Defensive: some progress-emitting tools (Clustal Omega's
        # "Progressive alignment progress: NN %" updates, MMseqs2's
        # status frames) use bare carriage returns to overwrite the
        # same line in-place. Without this translation a 1MB log
        # collapses to a single str.split('\n') entry and the regex
        # below picks the *first* counter ("1 out of 475") instead
        # of the latest.
        lines = log_content.replace('\r', '\n').strip().split('\n')

        # Parse prefiltering step.
        prefilter_pattern = r'Process prefiltering step (\d+) of (\d+)'
        for line in reversed(lines):
            match = re.search(prefilter_pattern, line)
            if match:
                progress['prefilter_step'] = int(match.group(1))
                progress['total_prefilter_steps'] = int(match.group(2))
                progress['current_step'] = 'prefilter'
                break

        # Parse alignment progress. MMseqs2 prints both
        # "[X / Y]" tick lines and "X out of Y" summary lines during
        # the `align` subcommand; surface whichever shows up most
        # recently so the modal can render a real percentage.
        align_pattern = r'(\d+)\s*(?:/|of|out of)\s*(\d+)'
        for line in reversed(lines):
            if any(k in line for k in (
                'Calculation of alignments',
                'Compute Smith-Waterman alignments',
                'aligned',
            )):
                continue  # banner-style lines, not counters
            # Only treat numeric ratios as alignment progress when the
            # nearby context says it's alignment — guards against
            # picking up unrelated counters like "step 1 of N" prefilter
            # lines we already parsed above.
            if 'align' not in line.lower():
                continue
            match = re.search(align_pattern, line)
            if match:
                cur = int(match.group(1))
                tot = int(match.group(2))
                if tot > 0 and cur <= tot:
                    progress['align_step'] = cur
                    progress['total_align_steps'] = tot
                    progress['current_step'] = 'align'
                    break

        # Determine current operation using the (possibly per-job)
        # operation list. `lines[-50:]` reversed walks the most recent
        # log lines from newest to oldest, so the matched stage reflects
        # the current activity rather than something from the start of
        # a long-running job.
        operations = log_operations if log_operations is not None else self.LOG_OPERATIONS
        for line in reversed(lines[-50:]):
            for keyword, operation in operations:
                if keyword in line:
                    progress['current_operation'] = operation
                    return progress

        return progress

    # Lines that are pure parameter echoes — MMseqs2 dumps the resolved
    # value of every flag at the top of each subcommand invocation
    # ("Translation mode 0", "Threads 8", "Min seq id 0.150"). Filter
    # them out of the "Latest log" display so the user sees real
    # activity instead of the most recent parameter dump.
    #
    # Constraints, tightened from a looser earlier version that
    # over-matched lines like "Number aligned 12345":
    #   - the title must be 1-3 capitalized words (each word starts
    #     uppercase, then optional lowercase / digits / hyphens). This
    #     matches MMseqs2's title format ("Index table fill", "Min
    #     seq id") but rejects sentence-style lines that begin with
    #     "Number " or "Computing " followed by lowercase content.
    #   - the value must be one short token (no spaces).
    #   - words like "of", "to", "and" anywhere in the title disqualify
    #     it — MMseqs2 only uses those in real activity messages
    #     ("Number of alignments", "Time for processing").
    _PARAM_ECHO_RE = re.compile(
        r'^([A-Z][a-z0-9\-]*)(?:\s+([A-Z][a-z0-9\-]*|[a-z]{1,4}))?'
        r'(?:\s+([A-Z][a-z0-9\-]*|[a-z]{1,4}))?'
        r'\s+(\d+(?:\.\d+)?(?:e[+\-]?\d+)?|true|false|nan|null)\s*$'
    )
    # Connectives that show up only in real activity lines; if any of
    # these appear, the line is informative and we keep it.
    _ACTIVITY_KEYWORDS = (
        " of ", " for ", " to ", " from ", " and ", " in ", " on ",
        " into ", " out ", " with ", "Number ", "Time ",
    )

    def _pick_informative_log_line(self, log_text: str) -> Optional[str]:
        """Return the most recent log line that's not a parameter echo."""
        if not log_text:
            return None
        candidates = [ln for ln in log_text.strip().split('\n') if ln.strip()]
        if not candidates:
            return None
        for line in reversed(candidates):
            stripped = line.strip()
            # Activity-keyword whitelist runs before the param-echo
            # regex so an informative line that happens to look like
            # "Number aligned 12345" is preserved.
            if any(k in stripped for k in self._ACTIVITY_KEYWORDS):
                return stripped
            if self._PARAM_ECHO_RE.match(stripped):
                continue
            # Empty headers like "=================" aren't useful either.
            if set(stripped) <= {'=', '-', ' '}:
                continue
            return stripped
        # Everything was a parameter echo — return None and let the
        # modal render `(idle)` rather than a stale parameter dump that
        # makes a long-finished job look like it's still echoing config.
        return None

    def print_detailed_status(self, job_id: str, watch: bool = False, animation_frame: int = 0):
        """Print formatted status with optional live updates

        .. deprecated::
            Use ``beak status -v`` or ``beak.cli.display.print_status()`` instead.
        """
        import warnings
        warnings.warn(
            "print_detailed_status() is deprecated. Use 'beak status -v' or "
            "beak.cli.display.print_status() instead.",
            DeprecationWarning, stacklevel=2
        )
        spinner = ['\u280b', '\u2819', '\u2839', '\u2838', '\u283c', '\u2834', '\u2826', '\u2827', '\u2807', '\u280f']

        if watch and animation_frame > 0:
            try:
                from IPython.display import clear_output
                clear_output(wait=True)
            except ImportError:
                print('\033[2J\033[H')

        status = self.detailed_status(job_id)

        print(f"\n{'='*60}")
        print(f"Job: {status['name']} ({status['job_id']})")
        print(f"Type: {self.JOB_TYPE.title()} | Status: {status['status']} | Runtime: {status['runtime']}")
        print(f"{'='*60}")

        if status['status'] in ['RUNNING', 'SUBMITTED']:
            if status.get('prefilter_step') and status.get('total_prefilter_steps'):
                total = status['total_prefilter_steps']
                current = status['prefilter_step']
                pct = (current / total) * 100

                bar_length = 40
                filled = int(bar_length * current / total)
                bar = '\u2588' * filled + '\u2591' * (bar_length - filled)

                icon = spinner[animation_frame % len(spinner)] if watch else '\u27f3'
                print(f"\n{icon} Prefilter: Step {current}/{total} ({pct:.1f}%)")
                print(f"  [{bar}]")

            if status.get('current_operation'):
                print(f"\n\U0001f504 {status['current_operation']}")

            if watch:
                print(f"\n(Press Ctrl+C to stop watching)")

        print(f"{'='*60}\n")

        if watch and status['status'] in ['RUNNING', 'SUBMITTED']:
            try:
                time.sleep(1)
                self.print_detailed_status(job_id, watch=True, animation_frame=animation_frame + 1)
            except KeyboardInterrupt:
                print("\nStopped watching.")

    # ── Submit ──────────────────────────────────────────────────────

    # How long submitting keeps trying to reach the server, in seconds.
    _SUBMIT_OUTAGE_SECONDS = 120
    # Set before submitting to tag the job's record, so `--reuse` can find a
    # job with the same inputs. Saved with the record, before the job starts.
    fingerprint = None
    # Slowest upload speed to allow for, in bytes per second.
    _MIN_UPLOAD_SPEED = 20_000

    def _run_setup(self, command: str, warn: bool = False,
                   verbose: bool = True):
        """Run a command that prepares a job, reconnecting if it drops.

        The command must be safe to run twice. Raises RuntimeError if it
        fails, unless `warn` is set.
        """
        result = self._retry_dropped(
            lambda: self._run_with_deadline(command), verbose,
            self._SUBMIT_OUTAGE_SECONDS, note="the job has not started yet",
            gave_up="The job was not started.")
        if not warn and not result.ok:
            raise RuntimeError(
                f"Could not prepare the job on the server: "
                f"{(result.stderr or command).strip()}")
        return result

    def _upload(self, local: str, remote: str, verbose: bool = True):
        """Upload a file for a job, reconnecting if the connection drops."""
        limit = (self._REPLY_TIMEOUT_SECONDS
                 + os.path.getsize(local) / self._MIN_UPLOAD_SPEED)

        def put():
            try:
                self._with_deadline(lambda: self.conn.put(local, remote), limit)
            except OSError as e:
                # A plain OSError with no errno is the server refusing the
                # write, which it does without giving a reason.
                if (type(e) is OSError and e.errno is None
                        and str(e) != 'Socket is closed'):
                    raise RuntimeError(
                        f"The server could not save {remote} ({e}). "
                        "Its disk may be full.") from e
                raise

        self._retry_dropped(
            put, verbose, self._SUBMIT_OUTAGE_SECONDS,
            note="the job has not started yet",
            gave_up="The job was not started.")

    def _start_job(self, job_id: str, script: str, record: Dict,
                   script_name: str = 'run.sh', verbose: bool = True) -> None:
        """Upload a job script, start it once, and record the job.

        The record is saved before the job starts, so a job that is running
        always has one. Creating `.started` works only the first time, so
        the start command can be repeated after a drop without starting a
        second copy; it then returns the pid of the first.
        """
        remote_path = f"{self.remote_job_dir}/{job_id}"
        script_path = f"{remote_path}/{script_name}"

        local_script = self._write_temp_script(script)
        try:
            self._upload(local_script, script_path, verbose)
        finally:
            os.unlink(local_script)

        if self.fingerprint:
            record = {**record, 'fingerprint': self.fingerprint}

        def save(pid):
            with self._mutate_job_db() as db:
                db[job_id] = {
                    **record,
                    'remote_path': remote_path,
                    'submitted_at': datetime.now().isoformat(),
                    'status': 'SUBMITTED',
                    'pid': pid,
                }

        pid_file = f"{remote_path}/pid.txt"
        command = (
            f"chmod +x {script_path}; "
            f"if mkdir {remote_path}/.started; then "
            f"nohup {script_path} > {remote_path}/nohup.out 2>&1 < /dev/null & "
            f"echo $! > {pid_file}; fi; "
            # After a drop, the first attempt may still be writing the pid.
            f"for i in 1 2 3 4 5 6 7 8 9 10; do "
            f"[ -s {pid_file} ] || [ ! -d {remote_path}/.started ] && break; "
            "sleep 0.5; done; "
            f'echo "BEAK_PID=$(cat {pid_file})"; echo BEAK_END'
        )

        def start():
            result = self._run_with_deadline(command)
            lines = result.stdout.split()
            if not lines or lines[-1] != 'BEAK_END':
                raise ConnectionError("the connection dropped")
            pid = lines[-2].partition('BEAK_PID=')[2]
            if not pid.isdigit():
                raise RuntimeError(
                    f"The server did not start job {job_id}: "
                    f"{(result.stderr or 'no process ID').strip()}")
            return pid

        save(None)
        save(self._retry_dropped(
            start, verbose, self._SUBMIT_OUTAGE_SECONDS,
            note="the job will not be started twice",
            gave_up=f"Job {job_id} may have started: check it with "
                    f"`beak status {job_id}`."))

    # ── Wait ────────────────────────────────────────────────────────

    # How long `wait()` keeps trying to reach the server, in seconds.
    _MAX_OUTAGE_SECONDS = 600

    @staticmethod
    def _is_connection_drop(error: Exception) -> bool:
        """True for errors that reconnecting could fix.

        A refused login or a changed host key is not one of them: retrying
        can't help, and repeated failed logins can lock an account.
        """
        from paramiko.ssh_exception import (
            AuthenticationException, BadHostKeyException, SSHException)

        # FileNotFoundError and PermissionError are problems with local
        # files, such as the SSH key.
        if isinstance(error, (AuthenticationException, BadHostKeyException,
                              FileNotFoundError, PermissionError)):
            return False
        if 'No authentication methods available' in str(error):
            return False
        return isinstance(error, (OSError, EOFError, SSHException))

    def _retry_dropped(self, check, verbose: bool, max_outage: float,
                       note: str, gave_up: str):
        """Return check(), reconnecting for up to `max_outage` seconds.

        `check` must be safe to repeat. Waits 5 s after the first failure,
        doubling up to 60 s. `note` ends the message shown on each retry
        and `gave_up` ends the final error.
        """
        dropped_at = None
        delay = 5
        while True:
            try:
                return check()
            except Exception as e:
                if not self._is_connection_drop(e):
                    raise
                reason = str(e) or type(e).__name__  # EOFError has no text
                now = time.monotonic()
                if dropped_at is None:
                    dropped_at = now
                if now - dropped_at >= max_outage:
                    raise ConnectionError(
                        f"Lost contact with the server for "
                        f"{max_outage / 60:g} minutes ({reason}). {gave_up}"
                    ) from e
                if verbose:
                    print(f"  Connection dropped ({reason}). "
                          f"Retrying in {delay} s; {note}.")
                try:
                    self.conn.close()  # the next command opens a new one
                except Exception:  # noqa: BLE001 — it is already broken
                    pass
                time.sleep(delay)
                delay = min(delay * 2, 60)

    def _retry_wait(self, check, job_id: str, verbose: bool,
                    max_outage: Optional[float]):
        """_retry_dropped for a started job, which a drop can't affect."""
        return self._retry_dropped(
            check, verbose,
            self._MAX_OUTAGE_SECONDS if max_outage is None else max_outage,
            note="the job is not affected",
            gave_up=f"Job {job_id} may still be running: check it with "
                    f"`beak status {job_id}`.")

    def _poll_until_finished(self, job_id: str, check_interval: float,
                             verbose: bool, label: str,
                             max_outage: Optional[float] = None) -> Dict:
        """Poll until the job ends and return its last status() dict."""
        if verbose:
            print(f"Waiting for {label.lower()} {job_id}...")

        while True:
            info = self._retry_wait(lambda: self.status(job_id), job_id,
                                    verbose, max_outage)
            status = info['status']
            runtime = info.get('runtime', 'unknown')
            if verbose:
                print(f"  [{runtime}] {status}")
            if status in self._TERMINAL_STATES or status == 'UNKNOWN':
                break
            time.sleep(check_interval)

        if verbose:
            if status == 'COMPLETED':
                took = '' if runtime == 'unknown' else f" in {runtime}"
                print(f"✓ {label} completed{took}")
            else:
                print(f"✗ {label} {status.lower()}")
        return info

    def wait(self, job_id: str, check_interval: int = 30,
             verbose: bool = True, show_progress: bool = False,
             max_outage: Optional[float] = None):
        """
        Wait for job completion

        Args:
            job_id: Job identifier
            check_interval: Seconds between checks
            verbose: Print updates
            show_progress: Show detailed progress (uses print_detailed_status)
            max_outage: Seconds to keep reconnecting if the server can't be
                reached (default 600). A refused login is raised immediately.
        """
        if show_progress:
            def watch():
                self.print_detailed_status(job_id, watch=True)
                return self.status(job_id)['status']
            return self._retry_wait(watch, job_id, verbose, max_outage)

        return self._poll_until_finished(
            job_id, check_interval, verbose, "Job", max_outage)['status']

    # ── List jobs ───────────────────────────────────────────────────

    def list_jobs(self, status_filter: Optional[str] = None) -> pd.DataFrame:
        """
        List jobs of this type, optionally filtered by status

        Args:
            status_filter: Optional status to filter by (RUNNING, COMPLETED, etc.)

        Returns:
            DataFrame with job information
        """
        job_db = self._load_job_db()

        # Filter by job type
        typed_jobs = {k: v for k, v in job_db.items()
                      if v.get('job_type') == self.JOB_TYPE}

        if not typed_jobs:
            return pd.DataFrame()

        jobs_list = []
        for job_id, info in typed_jobs.items():
            current_status = self.status(job_id)

            if status_filter and current_status['status'] != status_filter:
                continue

            row = {
                'job_id': job_id,
                'name': info['name'],
                'status': current_status['status'],
                'submitted': info['submitted_at'],
                'runtime': current_status['runtime']
            }
            row.update(self._list_jobs_extra_columns(info))
            jobs_list.append(row)

        df = pd.DataFrame(jobs_list)
        if not df.empty:
            df = df.sort_values('submitted', ascending=False)

        return df

    def _list_jobs_extra_columns(self, info: Dict) -> Dict:
        """Return extra columns for list_jobs. Override in subclasses."""
        return {}

    # ── Cancel / Cleanup / Log ──────────────────────────────────────

    @staticmethod
    def _uses_container(job_info: Dict) -> bool:
        """True if any part of the job runs in the embeddings container."""
        steps = job_info.get('steps') or []
        return (job_info.get('job_type') == 'embeddings'
                or any(s.get('type') == 'embeddings' for s in steps))

    def _in_container(self, command: str) -> str:
        """Shell text that runs a command, as root, in that container."""
        docker_dir, project_name, _ = self._resolve_docker_dir()
        return (f"(cd {shlex.quote(docker_dir)} && "
                f"docker compose --project-name {project_name} "
                f"exec -T embeddings {command} < /dev/null > /dev/null 2>&1)")

    def cancel(self, job_id: str):
        """Cancel a running job and its entire descendant tree.

        The launch script is `nohup bash run.sh &` and the actual worker
        (mmseqs / clustalo / mafft / muscle / docker exec) runs as a
        forked child. Killing only the recorded wrapper PID leaves the
        worker orphaned and still consuming CPU and memory — which is
        exactly what makes a runaway alignment "gum up the server." We
        walk descendants via `pgrep -P`, SIGTERM the whole tree, give it
        2s to flush, then SIGKILL anything still alive.
        """
        job_db = self._load_job_db()

        if job_id not in job_db:
            raise ValueError(f"Job {job_id} not found")

        pid = self._pid_in_shell(job_db[job_id])

        kill_tree = (
            'descendants() { '
            '  local p=$1 kids; '
            '  kids=$(pgrep -P "$p" 2>/dev/null); '
            '  for k in $kids; do descendants "$k"; echo "$k"; done; '
            '}; '
            f'PID={pid}; ALL=$(descendants $PID; echo $PID); '
            'kill -TERM $ALL 2>/dev/null; sleep 2; '
            'kill -KILL $ALL 2>/dev/null; true'
        )
        self.conn.run(kill_tree, warn=True, hide=True)

        remote_path = job_db[job_id]['remote_path']
        if self._uses_container(job_db[job_id]):
            # The tree above has only the docker client. What it started in
            # the container keeps running, so stop that by the job's path.
            self.conn.run(self._in_container(
                f"pkill -TERM -f -- {shlex.quote(remote_path + '/')}"),
                warn=True, hide=True)
        self.conn.run(
            f'echo "Job cancelled: $(date)" >> {remote_path}/status.txt && '
            f'echo "ENDED_EPOCH=$(date +%s)" >> {remote_path}/status.txt && '
            f'echo "CANCELLED" >> {remote_path}/status.txt',
            hide=True, warn=True,
        )

        # Reflect the cancellation locally so the layers panel and
        # `beak jobs` don't continue showing RUNNING until the next poll
        # re-derives status from the remote.
        with self._mutate_job_db() as db:
            entry = db.get(job_id)
            if entry is not None:
                entry['status'] = 'CANCELLED'
                entry['last_checked'] = datetime.now().isoformat()

        print(f"✓ Job {job_id} cancelled")

    def cleanup(self, job_id: str, keep_results: bool = False):
        """Clean up remote job files.

        Safety invariants — destroying the wrong directory on a
        workstation is unrecoverable, so the strict checks below run
        client-side AND the rm itself is gated server-side:

        1. The recorded `remote_path` must equal exactly
           `f"{self.remote_job_dir}/{job_id}"`. beak's submit codepaths
           always produce that form; any deviation means the manifest
           is wrong or has been edited, and we refuse rather than nuke.
        2. The path is `shlex.quote`d and the rm uses `--` so a
           tampered path with spaces, leading dashes, or shell
           metacharacters can't reroute the command.
        3. Server-side we require `[ -d "$p" ]` (directory exists) AND
           `[ ! -L "$p" ]` (not a symlink). The symlink check stops
           `rm -rf` from following a manual symlink to anywhere else
           on the host.

        These are belt-and-braces — the `remote_path == scratch_root /
        job_id` invariant alone should be sufficient on its own, but
        the cost of the extra guards is one shell test per cleanup.
        """

        job_db = self._load_job_db()

        if job_id not in job_db:
            raise ValueError(f"Job {job_id} not found")

        remote_path = (job_db[job_id] or {}).get('remote_path') or ''
        if not remote_path:
            raise ValueError(
                f"Job {job_id} has no remote_path recorded — refusing "
                f"to cleanup."
            )

        # Strict-equality check against the expected scratch path so a
        # corrupt or hand-edited manifest can't redirect the rm.
        expected = f"{self.remote_job_dir.rstrip('/')}/{job_id}"
        if remote_path.rstrip('/') != expected:
            raise ValueError(
                f"Refusing to cleanup {remote_path!r}: does not match "
                f"the expected scratch path {expected!r}. (If this is "
                f"intentional, run the rm by hand on the remote.)"
            )

        quoted = shlex.quote(remote_path)

        if keep_results:
            # Targeted cleanup of just the per-job `tmp/` subdir.
            res = self.conn.run(
                'set -e; '
                f'p={quoted}/tmp; '
                'if [ -d "$p" ] && [ ! -L "$p" ]; then rm -rf -- "$p"; fi',
                hide=True, warn=True,
            )
            if not res.ok:
                raise RuntimeError(
                    f"Remote cleanup of {remote_path}/tmp failed "
                    f"(exit={res.return_code}): "
                    f"{(res.stderr or res.stdout or '').strip()[:200]}"
                )
            print(f"✓ Cleaned up temp files for job {job_id}")
        else:
            take_over = ''
            if self._uses_container(job_db[job_id]):
                # The container writes as root, and rm can't delete those
                # files until they belong to this user. `-h` changes links
                # themselves, never what they point to.
                chown = self._in_container(
                    'chown -hR "$(id -u):$(id -g)" "$p"')
                take_over = (
                    'if [ -n "$(find "$p" ! -user "$(id -un)" -print -quit)" ]; '
                    f'then {chown} || true; fi; ')
            res = self.conn.run(
                'set -e; '
                f'p={quoted}; '
                'if [ -d "$p" ] && [ ! -L "$p" ]; then '
                f'{take_over}rm -rf -- "$p"; fi',
                hide=True, warn=True,
            )
            if not res.ok:
                # Do NOT pop the local jobs.json entry when the remote rm
                # failed — that would orphan the remote dir and leave the
                # user with no pointer to find it again. Surface the
                # failure so the caller (a TUI worker / cascade-cleanup)
                # can warn the user and offer a retry.
                raise RuntimeError(
                    f"Remote cleanup of {remote_path} failed "
                    f"(exit={res.return_code}): "
                    f"{(res.stderr or res.stdout or '').strip()[:200]}"
                )
            with self._mutate_job_db() as db:
                db.pop(job_id, None)
            print(f"✓ Cleaned up job {job_id}")

    def get_log(self, job_id: str, lines: int = 50):
        """Get the last N lines of job log for debugging"""
        job_db = self._load_job_db()
        if job_id not in job_db:
            print(f"Job {job_id} not found")
            return

        remote_path = job_db[job_id]['remote_path']

        files = self.conn.run(f'ls -la {remote_path}/', hide=True, warn=True)
        print("Files in job directory:")
        print(files.stdout)

        log = self.conn.run(
            f'tail -n {lines} {remote_path}/{self.LOG_FILE} 2>&1 || echo "No log file"',
            hide=True, warn=True
        )
        print(f"\n{self.LOG_FILE} (last {lines} lines):")
        print(log.stdout)

        nohup = self.conn.run(
            f'cat {remote_path}/nohup.out 2>&1 || echo "No nohup file"',
            hide=True, warn=True
        )
        print(f"\nNohup output:")
        print(nohup.stdout)

    def follow_log(self, job_id: str, interval: float = 2.0):
        """Stream the job log live, like `tail -f` — Ctrl-C to stop.

        Polls the remote log every `interval` seconds using a byte offset,
        so new lines appear without reprinting what was already shown.
        Exits cleanly when the job reaches a terminal state.
        """
        import time

        job_db = self._load_job_db()
        if job_id not in job_db:
            print(f"Job {job_id} not found")
            return

        remote_path = job_db[job_id]['remote_path']
        log_file = f"{remote_path}/{self.LOG_FILE}"

        # Show the last 20 lines first so the user has context, then stream.
        initial = self.conn.run(
            f'tail -n 20 {log_file} 2>&1 || echo "(no log yet)"',
            hide=True, warn=True,
        )
        print(initial.stdout, end='')

        # Offset starts at the current size so subsequent polls only emit new bytes.
        size_result = self.conn.run(
            f'wc -c < {log_file} 2>/dev/null || echo 0',
            hide=True, warn=True,
        )
        try:
            offset = int(size_result.stdout.strip() or 0)
        except ValueError:
            offset = 0

        try:
            while True:
                # Read any new bytes appended since the last offset.
                chunk = self.conn.run(
                    f'tail -c +{offset + 1} {log_file} 2>/dev/null',
                    hide=True, warn=True,
                )
                if chunk.stdout:
                    print(chunk.stdout, end='', flush=True)
                    offset += len(chunk.stdout.encode('utf-8', errors='replace'))

                # Stop once the job has finished.
                info = self.status(job_id)
                if info.get('status') in ('COMPLETED', 'FAILED', 'CANCELLED'):
                    break

                time.sleep(interval)
        except KeyboardInterrupt:
            print("\n(stopped)")

    # ── Docker support ──────────────────────────────────────────────

    def _resolve_docker_dir(self) -> tuple:
        """Resolve the Docker service directory and compose project name.

        Reads [docker] service_dir from config if set (shared across all
        beak users on the same remote); otherwise falls back to a
        per-user path under remote_job_dir.

        Returns:
            (docker_dir, project_name, is_shared)
        """
        from ..config import get_docker_config

        docker_cfg = get_docker_config()
        shared_dir = docker_cfg['service_dir']
        project_name = docker_cfg['project_name']

        if shared_dir:
            return shared_dir, project_name, True
        return f"{self.remote_job_dir}/docker", project_name, False

    # Published PyTorch CUDA wheel matrix — what tags exist on
    # download.pytorch.org/whl/<tag> AND the floor compute capability
    # each one ships kernels for. The compute-cap floor is the part
    # that actually bites: CUDA forward-compatibility (since 11.0)
    # makes any cu12X wheel runnable on any driver >= 525, but newer
    # wheels drop kernel binaries for older architectures even when
    # the driver itself would happily host them. cu128 is the canonical
    # example — it drops Pascal (6.1) and Volta (7.0), so picking it
    # by driver-version-match alone breaks 1080 Ti / P100 / V100 hosts.
    # Same trap was reported as `astral-sh/uv#14742` (`torch-backend=auto`
    # on a 1080 Ti).
    #
    # The compute-cap thresholds below are conservative — they reflect
    # what each wheel guarantees support for. Verified against PyTorch
    # 2.x release notes; bias toward "older minimum" rather than
    # "officially advertised" so the Dockerfile fallback only fires on
    # truly-unpublished tags.
    _PUBLISHED_PYTORCH_CUDA_WHEELS = (
        # (cuda_major, cuda_minor, min_compute_cap, tag)
        (11, 8, (3, 7), "cu118"),
        (12, 1, (5, 0), "cu121"),
        (12, 4, (5, 0), "cu124"),
        (12, 6, (5, 0), "cu126"),  # last wheel with Pascal/Volta kernels
        (12, 8, (7, 5), "cu128"),  # drops 6.x/7.0; adds Blackwell (12.0)
    )

    # When detection can't tell us anything (no nvidia-smi, parse error,
    # CPU-only host), default to cu126: runs on any CUDA-12.x driver via
    # forward-compat *and* has kernels for every GPU PyTorch supports
    # (5.0 → 9.0). Slightly older than the absolute newest wheel, but
    # safe across the entire fleet beak might be deployed against.
    _DEFAULT_TORCH_CUDA_TAG = "cu126"

    def _detect_torch_cuda_tag(self, fallback: str = _DEFAULT_TORCH_CUDA_TAG) -> str:
        """Pick a `cuXYZ` PyTorch wheel for the remote.

        Two signals from `nvidia-smi`:
          1. Driver's max-supported CUDA (from the human-readable
             ``CUDA Version: X.Y`` header line).
          2. Per-GPU compute capability (``--query-gpu=compute_cap``).

        Selection rule (matches NVIDIA's wheel-variant blog and the
        PyTorch forum guidance for mixed-GPU hosts):
          * Highest published wheel whose
            ``cuda_major == driver_major`` and
            ``(cuda_major, cuda_minor) < (driver_major, driver_minor)``
            and ``min_compute_cap <= host_min_compute_cap``.
          * If compute cap is unknown, cap at cu126 (= last wheel
            that ships Pascal/Volta kernels). Driver version alone is
            *not* enough — that's the exact bug the uv ``torch-backend
            =auto`` issue tracks, and it's what failed for us with
            ``cu128`` on a driver that reports CUDA 12.8.

        The strictly-less-than rule on ``(major, minor)`` is the part
        that fixes the patch-level trap: a `cu128` wheel built against
        CUDA toolkit 12.8.x can require a driver patch (12.8.y, y>x)
        that ``nvidia-smi`` doesn't expose. Stepping back one
        published minor (e.g. cu126 on a 12.8 driver) leans on CUDA
        forward-compat — which the docs guarantee inside a major
        family ≥ 11.0 — and sidesteps the patch-level drift entirely.

        Wheels older than the driver's major are still selectable —
        forward-compat covers them — but we don't go below the major
        because `cu118` on a CUDA-12 driver wastes kernels.

        Run-once-cache via attr so repeated submissions in the same
        process don't re-SSH for the same answer.
        """
        cached = getattr(self, "_torch_cuda_tag_cache", None)
        if cached is not None:
            return cached

        # One nvidia-smi roundtrip pulls both the driver's max CUDA
        # (header line) and the per-GPU compute caps. Newer drivers
        # (>=470) support `--query-gpu=compute_cap`; older ones
        # produce empty output for that flag, which we treat as
        # "unknown" and fall back on.
        result = self.conn.run(
            "nvidia-smi 2>/dev/null; echo '---compute---'; "
            "nvidia-smi --query-gpu=compute_cap "
            "--format=csv,noheader,nounits 2>/dev/null",
            hide=True, warn=True,
        )
        stdout = (result.stdout or "")

        driver_major = driver_minor = None
        for line in stdout.splitlines():
            line = line.strip()
            if line.startswith("CUDA Version: "):
                try:
                    parts = line.split(": ", 1)[1].strip().split(".")
                    driver_major, driver_minor = int(parts[0]), int(parts[1])
                except (ValueError, IndexError):
                    pass
                break

        # Compute cap section is everything after the sentinel. Take the
        # *minimum* — a wheel needs to support the slowest card so a
        # mixed-GPU host doesn't break submissions that land on the
        # older one.
        host_min_cc = None
        if "---compute---" in stdout:
            cc_block = stdout.split("---compute---", 1)[1]
            ccs = []
            for line in cc_block.strip().splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    maj_s, min_s = line.split(".")
                    ccs.append((int(maj_s), int(min_s)))
                except (ValueError, IndexError):
                    continue
            if ccs:
                host_min_cc = min(ccs)

        # No driver info at all → fallback (caller already gave us a
        # safe default).
        if driver_major is None:
            self._torch_cuda_tag_cache = fallback
            return fallback

        # Two-pass walk: first pass requires strictly-less-than the
        # driver's (major, minor) to dodge the patch-level trap; second
        # pass relaxes to ≤ in case the driver is at the bottom of its
        # major (12.1, 11.8) and there's no older wheel in the same
        # family. Picking an equal-version wheel for these old-but-
        # established CUDA releases is fine — patch-drift is a problem
        # for the HIGHEST minor of a current release, not for long-
        # settled versions like cu121 or cu118. Returning ``None`` when
        # a pass finds nothing in-major distinguishes "found nothing"
        # from "legitimately selected the fallback value".
        def _walk(strict: bool) -> Optional[str]:
            chosen: Optional[str] = None
            for cu_major, cu_minor, min_cc, tag in self._PUBLISHED_PYTORCH_CUDA_WHEELS:
                if cu_major != driver_major:
                    continue
                if strict:
                    if (cu_major, cu_minor) >= (driver_major, driver_minor):
                        continue
                else:
                    if (cu_major, cu_minor) > (driver_major, driver_minor):
                        continue
                if host_min_cc is not None and min_cc > host_min_cc:
                    continue
                chosen = tag
            return chosen

        best = _walk(strict=True) or _walk(strict=False) or fallback

        self._torch_cuda_tag_cache = best
        return best

    def _ensure_docker_service(self, service_name: str = "embeddings"):
        """Ensure the Docker service is deployed, up to date, and running.

        Always re-uploads the local Docker source files (they're tiny) and
        runs `up -d --build` so source changes land on every submission.
        Docker layer caching makes this near-free when nothing changed, and
        it prevents the "remote dir exists but some file is missing / stale"
        failure mode where the build fails but the service never redeploys.

        When [docker] service_dir is configured, the service is shared across
        all beak users on the remote — the first user triggers the build,
        everyone else's `docker compose ps` sees it already running and
        short-circuits to exec-only.
        """
        docker_dir, project_name, is_shared = self._resolve_docker_dir()
        compose = f"docker compose --project-name {project_name}"

        # Preflight: fail helpfully if a shared dir is configured but unwritable
        if is_shared:
            writable = self.conn.run(
                f'mkdir -p {docker_dir} 2>/dev/null && [ -w {docker_dir} ] && echo OK || echo NO',
                hide=True, warn=True,
            )
            if writable.stdout.strip() != 'OK':
                raise PermissionError(
                    f"Shared Docker service dir {docker_dir!r} is not writable "
                    f"by user {self.conn.user!r}. Ask the admin to grant group "
                    f"write access, or unset `docker.service_dir` in your config "
                    f"to use a per-user deployment at {self.remote_job_dir}/docker."
                )
        else:
            self.conn.run(f'mkdir -p {docker_dir}', hide=True)

        self._upload_docker_files(docker_dir)

        # Pick a torch CUDA wheel that matches the host's driver. We
        # query the driver's reported max-supported CUDA version
        # (e.g. "12.8" on a CUDA 12.8 driver) and translate to the
        # PyTorch wheel tag (e.g. "cu128"). The Dockerfile's build
        # arg + shell-fallback handles the case where the requested
        # tag isn't published yet — at worst we land on cu121, which
        # works for any CUDA-12.x driver. Without this, every host
        # gets the same hardcoded wheel and breaks on drivers
        # outside its compatible range.
        torch_cuda_tag = self._detect_torch_cuda_tag()

        # Always run `up -d --build`. Docker layer caching makes this near-
        # free when nothing changed (a few seconds of compose overhead), and
        # it's the only way changes to the uploaded source files actually
        # land in the running container — COPY instructions only re-execute
        # when the build runs. A previous short-circuit skipped the rebuild
        # when the service was already running, which meant source-level
        # bug fixes silently failed to deploy.
        where = "shared" if is_shared else "per-user"
        print(
            f"Starting Docker service '{service_name}' ({where}, "
            f"torch wheel: {torch_cuda_tag}, build if needed)..."
        )
        with self.conn.cd(docker_dir):
            build_result = self.conn.run(
                f'{compose} build --build-arg TORCH_CUDA_TAG={torch_cuda_tag}',
                hide=True, warn=True,
            )
            if not build_result.ok:
                # Surface the actual error in the exception message so
                # callers (TUI submit modal, CLI) see *why* the build
                # failed without having to ssh into the remote and dig
                # through logs. Tail the output to keep the message
                # readable — full output is still on the conn's logs.
                tail = _tail_lines(build_result.stdout, 20)
                stderr_tail = _tail_lines(build_result.stderr, 10)
                detail = tail
                if stderr_tail.strip():
                    detail += "\n--- stderr ---\n" + stderr_tail
                raise RuntimeError(
                    f"Docker build failed (exit {build_result.exited}, "
                    f"torch wheel tag: {torch_cuda_tag}).\n{detail}"
                )
            # `--remove-orphans` cleans up stale containers from a
            # previous compose project name (we saw this with
            # `docker-embeddings-1` lingering in a restart loop after
            # a service-dir rename). `--force-recreate` rebuilds the
            # container even when only the image changed underneath
            # — without it, a Dockerfile bump (e.g. base image change)
            # produces a name conflict on `up`:
            #   "Conflict. The container name '/beak-embeddings-1' is
            #    already in use by container ..."
            # because compose tries to start a new container with the
            # same name as the running one. force-recreate stops + rms
            # the old one first.
            result = self.conn.run(
                f'{compose} up -d --remove-orphans --force-recreate',
                hide=True, warn=True,
            )
            # Stale-state recovery. `up --force-recreate` can fail in
            # several ways when a previous run left the daemon in a
            # half-finished state — names conflicting with a stopped
            # container, a temp-renamed container the daemon can't
            # find ("No such container: <hash>_beak-embeddings-1"),
            # or a project-name change that orphaned the old set.
            # Whenever any of those signatures show up, do a hard
            # teardown — `down -v --remove-orphans`, plus a
            # belt-and-braces `docker rm -f` against every container
            # whose name contains the service name (catches the
            # hash-prefixed rename-in-progress case the docker filter
            # would otherwise miss because the daemon-side rename
            # didn't update the compose label) — and retry once.
            if not result.ok:
                blob = (
                    (result.stderr or '').lower()
                    + (result.stdout or '').lower()
                )
                stale_state = any(s in blob for s in (
                    'conflict', 'already in use',
                    'no such container',
                    'name is reserved',
                    'name is already used',
                    'rename',
                ))
                if stale_state:
                    print(
                        "  Docker container in stale state — full reset "
                        "(down -v, rm -f) and retry."
                    )
                    # SAFETY: scope the rm to compose-tagged containers
                    # only. The earlier `--filter "name={service_name}"`
                    # was a substring match, which on a shared remote
                    # would have killed any container whose name
                    # contained "embeddings" (e.g. a colleague's
                    # `embeddings-api` or `my-embeddings-test`). Compose
                    # tags every container it creates with the
                    # `com.docker.compose.project` label, so filtering
                    # by that label is exactly the set we care about
                    # and nothing else. Same protection applies to the
                    # network rm — networks created by `up` carry the
                    # same project label.
                    self.conn.run(
                        # 1. Clean compose-managed teardown (best
                        #    effort — may already be partially down).
                        f'{compose} down --remove-orphans -v 2>/dev/null; '
                        # 2. Force-remove only this project's
                        #    containers (catches the hash-prefixed
                        #    rename-in-progress variant compose
                        #    creates during `--force-recreate`).
                        f'docker ps -aq '
                        f'--filter "label=com.docker.compose.project={project_name}" '
                        f'| xargs -r docker rm -f 2>/dev/null; '
                        # 3. Same label scope for networks.
                        f'docker network ls -q '
                        f'--filter "label=com.docker.compose.project={project_name}" '
                        f'| xargs -r docker network rm 2>/dev/null',
                        hide=True, warn=True,
                    )
                    result = self.conn.run(
                        f'{compose} up -d --remove-orphans --force-recreate',
                        hide=True, warn=True,
                    )
        if not result.ok:
            tail = _tail_lines(result.stdout, 20)
            stderr_tail = _tail_lines(result.stderr, 10)
            detail = tail
            if stderr_tail.strip():
                detail += "\n--- stderr ---\n" + stderr_tail
            raise RuntimeError(
                f"Docker service '{service_name}' failed to start "
                f"(exit {result.exited}).\n{detail}"
            )

        # Wait for the container to actually be ready for exec.
        # `up -d` returns as soon as the container is *started*, but the
        # runtime may still be booting its PID 1 — any immediate `exec` can
        # hit "OCI runtime exec failed: procReady not received".
        self._wait_for_container_ready(docker_dir, project_name, service_name)
        print(f"✓ Docker service '{service_name}' is up")

    def _wait_for_container_ready(self, docker_dir: str, project_name: str,
                                  service_name: str, max_wait_s: int = 60):
        """Poll `docker compose exec <service> true` until it succeeds.

        Each probe has its own 5s `timeout` so a hung Docker API doesn't
        wedge the whole loop — we always make forward progress and either
        succeed or surface a descriptive error pointing at `docker ps -a`
        on the remote.
        """
        # Also include `docker compose ps` output on failure so the user
        # can tell whether the container is Up / Restarting / Exited.
        with self.conn.cd(docker_dir):
            result = self.conn.run(
                f'for i in $(seq 1 {max_wait_s // 2}); do '
                f'  if timeout 5s docker compose --project-name {project_name} '
                f'exec -T {service_name} true 2>/dev/null; then '
                f'    echo READY; exit 0; '
                f'  fi; '
                f'  sleep 2; '
                f'done; '
                f'echo TIMEOUT; '
                f'docker compose --project-name {project_name} ps 2>&1 || true',
                hide=True, warn=True,
            )
        if 'READY' not in (result.stdout or ''):
            raise RuntimeError(
                f"Docker service '{service_name}' started but the container "
                f"was not ready for exec within {max_wait_s}s.\n"
                f"{result.stdout.strip()}\n"
                f"Try a clean recreate:\n"
                f"  ssh <remote> 'cd {docker_dir} && "
                f"docker compose --project-name {project_name} "
                f"down --remove-orphans && "
                f"docker compose --project-name {project_name} up -d --build'"
            )

    def _upload_docker_files(self, docker_dir: str):
        """Upload the Docker source bundle from the installed package to the remote.

        Missing optional files (e.g., .dockerignore) are silently skipped;
        the Dockerfile and generate_embeddings.py are required.
        """
        self.conn.run(f'mkdir -p {docker_dir}', hide=True)

        # Prefer importlib.resources (stdlib) over the deprecated pkg_resources.
        try:
            from importlib.resources import files as _resource_files
            docker_files_dir = Path(str(_resource_files('beak').joinpath('remote/docker')))
        except (ImportError, AttributeError):
            # Python < 3.9 fallback
            from pkg_resources import resource_filename
            docker_files_dir = Path(resource_filename('beak', 'remote/docker'))

        required = ['Dockerfile', 'docker-compose.yml', 'generate_embeddings.py']
        optional = ['requirements.txt', '.dockerignore']

        for filename in required:
            local_path = docker_files_dir / filename
            if not local_path.exists():
                raise FileNotFoundError(
                    f"Required Docker source file missing from package: {local_path}"
                )
            self.conn.put(str(local_path), f"{docker_dir}/{filename}")

        for filename in optional:
            local_path = docker_files_dir / filename
            if local_path.exists():
                self.conn.put(str(local_path), f"{docker_dir}/{filename}")

    def _deploy_docker_service(self, service_name: str = "embeddings"):
        """Alias retained for compatibility; delegates to _ensure_docker_service."""
        self._ensure_docker_service(service_name)

    def _docker_exec(self, command: str, service_name: str = "embeddings"):
        """Execute a command inside the Docker container for this service."""
        docker_dir, project_name, _ = self._resolve_docker_dir()
        with self.conn.cd(docker_dir):
            return self.conn.run(
                f'docker compose --project-name {project_name} exec -T {service_name} {command}',
                hide=True,
            )
