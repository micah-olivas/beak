"""Append-only record of every operation that touched a project.

`<project>/history.toml` answers "where did this data come from, and
with what settings?" — for the target, for each homolog set, for each
derived layer. One `[[run]]` per operation, local and remote alike:

    [[run]]
    id = "run_0007"
    action = "homologs.search"
    tool = "mmseqs2"
    tool_version = "15-6f452"
    status = "completed"
    set = "Extensive"
    job_id = "a9fb17ad"

    [run.params]
    preset = "exhaustive"
    s = 8.5
    max_seqs = 100000

    [[run.outputs]]
    path = "homologs/sets/Extensive/sequences.fasta"
    n_records = 7013

Why this file exists at all: the full parameter set for a remote job
lives in `~/.beak/jobs.json`, and `RemoteJobManager.cleanup()` drops
that entry as soon as the artefact has been pulled (the L1 auto-
cleanup contract in CLAUDE.md). The manifest keeps only a `job_id`
pointer, so once scratch is reclaimed the settings that produced a
7000-sequence homolog set are gone — the pointer dangles. Recording
the run at pull time, *before* cleanup, copies the parameters
somewhere durable and project-local.

This runs parallel to `beak.project.toml` rather than replacing it.
The manifest stays the source of truth for "what is populated now";
history is the append-only record of "what was done, in order".
Nothing reads history to reconstruct state.
"""

import hashlib
import os
import shlex
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from .manifest import file_lock, read_toml, write_toml_atomic

HISTORY_FILE = "history.toml"

# Files larger than this are recorded by size alone. Hashing runs on
# the pull path, and an embeddings tarball can be several GB — the
# artefacts whose identity actually matters (FASTAs, alignments,
# parquet tables) are all orders of magnitude under the cap, so it
# effectively only skips the ones where hashing would stall a pull.
MAX_HASH_BYTES = 512 * 1024 * 1024

_HASH_CHUNK = 1024 * 1024

# Bump when the on-disk shape changes incompatibly. Readers should
# tolerate a file written by a newer beak rather than crashing.
HISTORY_SCHEMA = 1

# Maps a jobs.json `job_type` to the tool that actually ran. `align`
# is resolved from the record's `algorithm` field instead, since the
# alignment manager fans out over three binaries.
#
# Values are the remote *binary* names, not friendly names, so they
# line up with `RemoteJobManager.VERSION_PROBES` and a recorded
# `tool` / `tool_version` pair names something you can actually run.
_TOOL_FOR_JOB_TYPE = {
    "search": "mmseqs",
    "taxonomy": "mmseqs",
    "embed": "esm",
    "embeddings": "esm",
    "hmmer": "hmmscan",
    "af2": "colabfold_batch",
}


def _toml_safe(value: Any) -> Any:
    """Coerce `value` into something tomli_w can serialize.

    tomli_w rejects None outright and has no encoder for numpy scalars
    or Path objects, both of which reach us from callers that pass a
    manager's parameter dict through unchanged. A single bad value in
    an otherwise-good params dict would abort the whole append and,
    because history is written before scratch cleanup, block the pull.
    Coerce rather than raise: a stringified value still records what
    happened, where a crash records nothing.

    Returns `None` for values that should be dropped by the caller.
    """
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (datetime, date)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            safe = _toml_safe(v)
            if safe is not None:
                out[str(k)] = safe
        return out
    if isinstance(value, (list, tuple, set)):
        items = [_toml_safe(v) for v in value]
        return [v for v in items if v is not None]
    # numpy scalars and anything else with a Python equivalent.
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return _toml_safe(item())
        except Exception:  # noqa: BLE001
            pass
    return str(value)


def _clean(mapping: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """`_toml_safe` a dict and drop keys whose value is None/empty."""
    if not mapping:
        return {}
    out = _toml_safe(dict(mapping))
    return {k: v for k, v in out.items() if v is not None and v != ""}


def history_path(project_path: Path) -> Path:
    return Path(project_path) / HISTORY_FILE


def read_runs(project_path: Path) -> List[Dict[str, Any]]:
    """Every recorded run, oldest first. Empty list if no history yet.

    A malformed history file returns `[]` rather than raising — a
    corrupt provenance record must never make a project unopenable.
    """
    path = history_path(project_path)
    if not path.exists():
        return []
    try:
        data = read_toml(path)
    except Exception:  # noqa: BLE001
        return []
    runs = data.get("run")
    return list(runs) if isinstance(runs, list) else []


def next_run_id(runs: List[Dict[str, Any]]) -> str:
    """`run_0001`, counting from the highest id already present.

    Derived from the max rather than the length so deleting a run by
    hand can't cause a later append to reuse an id that already
    appears in someone's notes.
    """
    highest = 0
    for run in runs:
        raw = str(run.get("id") or "")
        if raw.startswith("run_"):
            try:
                highest = max(highest, int(raw[4:]))
            except ValueError:
                continue
    return f"run_{highest + 1:04d}"


def record_run(
    project_path: Path,
    action: str,
    *,
    tool: Optional[str] = None,
    tool_version: Optional[str] = None,
    params: Optional[Dict[str, Any]] = None,
    set_name: Optional[str] = None,
    model: Optional[str] = None,
    status: str = "completed",
    job_id: Optional[str] = None,
    host: Optional[str] = None,
    remote_path: Optional[str] = None,
    database: Optional[Dict[str, Any]] = None,
    commands: Optional[List[str]] = None,
    invocation: Optional[str] = None,
    inputs: Optional[List[Dict[str, Any]]] = None,
    outputs: Optional[List[Dict[str, Any]]] = None,
    started_at: Optional[datetime] = None,
    finished_at: Optional[datetime] = None,
    note: Optional[str] = None,
) -> str:
    """Append one `[[run]]` to the project's history. Returns its id.

    `action` is a dotted verb from the vocabulary in ACTIONS —
    `homologs.search`, `homologs.filter`, `embeddings.compute`, and so
    on. Everything else is optional; only the fields that carry a
    value are written, so a local filter produces a four-line entry
    while a remote search produces a full one.

    `inputs`/`outputs` are dicts of `{path, n_records, bytes, sha256}`,
    built by `artefact()`. Paths are recorded relative to the project
    directory so history stays valid when a project is moved or handed
    to a collaborator, and the hash pins which version of each file the
    run touched.

    `commands` are the tool command lines that did the work (extracted
    from the remote job script); `invocation` is how beak itself was
    asked, captured in the issuing process — see `current_invocation`.

    The read-append-write cycle runs under `file_lock`, so two TUI
    workers pulling different layers at once can't lose one another's
    entry to a last-writer-wins overwrite.
    """
    path = history_path(project_path)
    entry: Dict[str, Any] = {}

    with file_lock(path):
        data: Dict[str, Any] = {}
        if path.exists():
            try:
                data = read_toml(path)
            except Exception:  # noqa: BLE001
                # Unreadable history: preserve the bytes for forensics
                # rather than silently overwriting someone's record.
                stamp = (finished_at or datetime.now()).strftime("%Y%m%d%H%M%S")
                try:
                    path.replace(path.with_suffix(f".toml.corrupt-{stamp}"))
                except OSError:
                    pass
                data = {}

        runs = data.get("run")
        if not isinstance(runs, list):
            runs = []

        entry["id"] = next_run_id(runs)
        entry["action"] = action
        entry["status"] = status
        if tool:
            entry["tool"] = tool
        if tool_version:
            entry["tool_version"] = tool_version
        entry["beak_version"] = _beak_version()
        if set_name:
            entry["set"] = set_name
        if model:
            entry["model"] = model
        if job_id:
            entry["job_id"] = job_id
        if host:
            entry["host"] = host
        if remote_path:
            entry["remote_path"] = remote_path
        if started_at:
            entry["started_at"] = started_at
        entry["finished_at"] = finished_at or datetime.now()
        if invocation:
            entry["invocation"] = invocation
        if note:
            entry["note"] = note

        # Arrays of plain strings still serialize inline, so `commands`
        # can sit among the scalars where it reads best — right after
        # the invocation that asked for them.
        clean_commands = [str(c).strip() for c in (commands or []) if str(c).strip()]
        if clean_commands:
            entry["commands"] = clean_commands

        # Sub-tables must follow the scalar keys above; tomli_w orders
        # them by insertion, so append them last or the emitted TOML
        # puts later scalars inside [run.params].
        clean_params = _clean(params)
        if clean_params:
            entry["params"] = clean_params
        clean_db = _clean(database)
        if clean_db:
            entry["database"] = clean_db
        clean_inputs = [_clean(i) for i in (inputs or [])]
        clean_inputs = [i for i in clean_inputs if i]
        if clean_inputs:
            entry["inputs"] = clean_inputs
        clean_outputs = [_clean(o) for o in (outputs or [])]
        clean_outputs = [o for o in clean_outputs if o]
        if clean_outputs:
            entry["outputs"] = clean_outputs

        runs.append(entry)
        data["schema"] = HISTORY_SCHEMA
        data["run"] = runs
        write_toml_atomic(path, data)

    return entry["id"]


def artefact(project_path: Path, file_path: Path,
             n_records: Optional[int] = None) -> Dict[str, Any]:
    """Describe a file as an input/output entry.

    Path is recorded relative to the project so the record survives
    the project directory being moved or copied to another machine.
    Size is read from the filesystem; a missing file still produces an
    entry (recording that it was *meant* to be written is better than
    a silent gap), just without `bytes`.

    `n_records` means whatever the artefact counts — sequences for a
    FASTA, rows for a parquet, files for a directory of embeddings.

    Regular files also get a `sha256`, which is what makes a recorded
    run checkable: it pins *which version* of a file the run consumed
    or produced, so `beak project history --check` can tell whether the
    alignment on disk is still the one a given run wrote, and two
    projects can be compared for a shared input. Files over
    `MAX_HASH_BYTES` record size only.

    Directories are summed recursively for `bytes` and get no hash —
    `stat()` on a directory reports the size of the entry, not of the
    tree, and walking a multi-GB embeddings dir to hash it would stall
    the pull that is recording it.
    """
    file_path = Path(file_path)
    try:
        rel = str(file_path.resolve().relative_to(Path(project_path).resolve()))
    except ValueError:
        rel = str(file_path)
    out: Dict[str, Any] = {"path": rel}
    if n_records is not None:
        out["n_records"] = int(n_records)

    if file_path.is_dir():
        total = 0
        for root, _dirs, files in os.walk(file_path):
            for name in files:
                try:
                    total += (Path(root) / name).stat().st_size
                except OSError:
                    continue
        out["bytes"] = total
        return out

    try:
        out["bytes"] = file_path.stat().st_size
    except OSError:
        # Never written, or already gone. Recording the intended output
        # is still better than a silent gap.
        return out

    digest = sha256_of(file_path)
    if digest:
        out["sha256"] = digest
    return out


def sha256_of(file_path: Path) -> Optional[str]:
    """Hex sha256 of a file, or None if unreadable or over the cap."""
    file_path = Path(file_path)
    try:
        if file_path.stat().st_size > MAX_HASH_BYTES:
            return None
        digest = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(_HASH_CHUNK), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def current_invocation() -> str:
    """How beak was invoked in this process, as a copy-pasteable line.

    Recorded so a run says not just what ran remotely but how it was
    asked for — `beak search x.fasta --db uniprotkb --preset
    exhaustive` versus `beak ui`, which distinguishes a scripted,
    reproducible operation from an interactive one.

    Must be captured in the process that *issues* the operation. A
    remote job is recorded at pull time, often by the TUI, so its
    invocation is stored in the job record at submit time and lifted
    from there — reading argv at pull time would claim every search was
    issued by `beak ui`.
    """
    argv = list(sys.argv) or ["beak"]
    argv[0] = Path(argv[0]).name
    try:
        return shlex.join(argv)
    except AttributeError:  # Python < 3.8
        return " ".join(shlex.quote(a) for a in argv)


def verify_outputs(project_path: Path,
                   runs: Optional[List[Dict[str, Any]]] = None
                   ) -> List[Dict[str, Any]]:
    """Compare each run's recorded output hashes against what's on disk.

    Returns one row per recorded output, oldest run first, each with a
    `status`:

        ok          the file is byte-identical to what the run wrote
        changed     the file exists but its content differs
        missing     the file is gone
        unhashed    no sha256 was recorded (a directory, or over the cap)
        superseded  a later run rewrote this path, so this run's hash
                    is not what the file is expected to hold now

    `superseded` matters because history is append-only: after a filter
    rewrites `sequences.fasta`, the search run that originally produced
    it legitimately no longer matches, and reporting that as `changed`
    would cry wolf on every project that has ever been filtered.
    """
    project_path = Path(project_path)
    runs = read_runs(project_path) if runs is None else list(runs)

    # Last writer per path wins; everything earlier is superseded.
    last_writer: Dict[str, int] = {}
    for index, run in enumerate(runs):
        for out in run.get("outputs") or []:
            if out.get("path"):
                last_writer[str(out["path"])] = index

    # One hash per file, however many runs reference it.
    digests: Dict[str, Optional[str]] = {}
    rows: List[Dict[str, Any]] = []

    for index, run in enumerate(runs):
        for out in run.get("outputs") or []:
            rel = str(out.get("path") or "")
            if not rel:
                continue
            row = {
                "run": run.get("id"),
                "action": run.get("action"),
                "path": rel,
                "recorded_sha256": out.get("sha256"),
            }
            target = project_path / rel
            if last_writer.get(rel) != index:
                row["status"] = "superseded"
            elif not target.exists():
                row["status"] = "missing"
            elif not out.get("sha256"):
                row["status"] = "unhashed"
            else:
                if rel not in digests:
                    digests[rel] = sha256_of(target)
                row["actual_sha256"] = digests[rel]
                row["status"] = ("ok" if digests[rel] == out["sha256"]
                                 else "changed")
            rows.append(row)
    return rows


def fields_from_job(job_id: str, job_record: Dict[str, Any],
                    action: Optional[str] = None) -> Dict[str, Any]:
    """Lift the durable parts of a `~/.beak/jobs.json` entry into run fields.

    This is the whole point of the module: the job record holds the
    complete parameter set, and it is about to be deleted by scratch
    cleanup. Returns kwargs for `record_run`, so a pull worker only
    has to add the action and the outputs.

    Pass `action` when the record might be a pipeline job. A pipeline
    stores one `steps` entry per stage instead of a flat `parameters`
    dict, so the action is what says which stage's parameters produced
    the artefact being pulled.
    """
    record = job_record or {}
    job_type = str(record.get("job_type") or "")

    if job_type == "pipeline":
        step = _pipeline_step_for(record, action)
        if step is not None:
            # Re-enter with a record shaped like the standalone job
            # this step stands in for, so one code path handles both.
            merged = {k: v for k, v in step.get("params", {}).items()}
            synthetic = {
                "job_type": step.get("type") or "",
                "parameters": {k: v for k, v in merged.items()
                               if k not in ("database", "preset",
                                            "algorithm", "output_format")},
                "remote_path": record.get("remote_path"),
                "submitted_at": record.get("submitted_at"),
                # A pipeline runs one script for every stage, so its
                # commands and invocation belong to the whole job, not
                # to the step. Carry them through unfiltered — better a
                # superset than nothing. `commands` is narrowed to this
                # step's tool below.
                "commands": record.get("commands"),
                "invocation": record.get("invocation"),
            }
            for key in ("database", "preset", "algorithm", "output_format"):
                if merged.get(key) is not None:
                    synthetic[key] = merged[key]
            return fields_from_job(job_id, synthetic)

    tool = _TOOL_FOR_JOB_TYPE.get(job_type)
    if job_type == "align":
        tool = record.get("algorithm") or "clustalo"

    params = dict(record.get("parameters") or {})
    # `preset` sits beside `parameters` rather than inside it, but it
    # is the field a user is most likely to be looking for.
    if record.get("preset"):
        params.setdefault("preset", record["preset"])
    if job_type == "align" and record.get("output_format"):
        params.setdefault("output_format", record["output_format"])

    database = {}
    if record.get("database"):
        database["name"] = record["database"]
    if record.get("database_path"):
        database["path"] = record["database_path"]

    started_at = None
    raw_start = record.get("submitted_at")
    if raw_start:
        try:
            started_at = datetime.fromisoformat(str(raw_start))
        except ValueError:
            started_at = None

    # Keep only the commands run by this job's own tool. A pipeline
    # script issues mmseqs, clustalo and taxonomy calls in sequence;
    # attributing all of them to the alignment run would misreport what
    # produced the alignment.
    commands = [str(c) for c in (record.get("commands") or []) if str(c).strip()]
    if tool and commands:
        matching = [c for c in commands if c.split(None, 1)[:1] == [tool]]
        # `docker compose … exec … python generate_embeddings.py` is the
        # embeddings tool but its first token is `docker`, so an empty
        # match means "can't attribute" rather than "nothing ran".
        commands = matching or commands

    fields: Dict[str, Any] = {
        "job_id": job_id,
        "tool": tool,
        "params": params,
        "database": database,
        "commands": commands,
        "invocation": record.get("invocation"),
        "started_at": started_at,
        "remote_path": record.get("remote_path"),
    }
    if record.get("model"):
        fields["model"] = record["model"]
    return {k: v for k, v in fields.items() if v}


# Which pipeline step produced the artefact for a given action. A
# pipeline job_id is stamped onto several manifest layers at once, so
# the action is the only thing distinguishing "the search settings"
# from "the alignment settings" within one record.
_STEP_FOR_ACTION = {
    "homologs.search": "search",
    "homologs.align": "align",
    "taxonomy.lca": "taxonomy",
    "taxonomy.fetch": "taxonomy",
    "embeddings.compute": "embed",
}


def _pipeline_step_for(record: Dict[str, Any],
                       action: Optional[str]) -> Optional[Dict[str, Any]]:
    """The `steps` entry matching `action`, or None if it can't be told."""
    steps = record.get("steps")
    if not isinstance(steps, list):
        return None
    wanted = _STEP_FOR_ACTION.get(action or "")
    if wanted is None:
        return None
    for step in steps:
        if isinstance(step, dict) and step.get("type") == wanted:
            return step
    return None


def _beak_version() -> str:
    try:
        from .. import __version__
        return str(__version__)
    except Exception:  # noqa: BLE001
        return ""


# The dotted-verb vocabulary. Kept as a module constant so the CLI can
# validate a `--action` filter and so the set of things beak claims to
# track is readable in one place.
ACTIONS = (
    "project.init",
    "project.rename",
    "homologs.search",
    "homologs.align",
    "homologs.filter",
    "homologs.dedupe",
    "homologs.rename",
    "homologs.delete",
    "taxonomy.fetch",
    "taxonomy.lca",
    "embeddings.compute",
    "embeddings.delete",
    "domains.scan",
    "structures.fetch",
)
