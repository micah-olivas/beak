import uuid
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Union

from .base import RemoteJobManager, job_script_preamble


class MMseqsSearch(RemoteJobManager):
    """MMseqs2 search job manager for remote execution"""

    JOB_TYPE = 'search'
    LOG_FILE = 'mmseqs.log'
    # One detection keyword per logical stage, ordered top-to-bottom by
    # MMseqs2's pipeline order. Bare "align" is intentionally not used
    # here — it matches the `align` subcommand invocation banner before
    # the actual alignment work has started, which gives a misleading
    # "Aligning" indicator while the prefilter result database is still
    # being merged. `Calculation of alignments` is emitted by MMseqs2
    # only when SW alignment work genuinely begins.
    LOG_OPERATIONS = [
        ('Index table:',              'Loading k-mer index'),
        ('Process prefiltering step', 'Prefiltering'),
        ('Calculation of alignments', 'Aligning hits'),
        ('convertalis',               'Formatting results'),
    ]

    AVAILABLE_DBS = {
        # AlphaFold's reduced BFD, converted from the shipped FASTA
        # (`mmseqs createdb bfd-first_non_consensus_sequences.fasta
        # bfd_reduced`); MMseqs2 can't search the FASTA directly.
        'bfd': 'bfd_reduced',
        'gtdb': 'GTDB',
        'swissprot': 'swissprot',
        'trembl': 'TrEMBL',
        'uniprotkb': 'UniProtKB',
        'uniref100': 'UniRef100',
        'uniref90': 'UniRef90',
        'uniref50': 'uniref50',
        'nt_rna': 'nt_rna_2023_02_23_clust_seq_id_90_cov_80_rep_seq.fasta',
        'pdb_seqres': 'pdb_seqres_2022_09_28.fasta',
        'rfam': 'rfam_14_9_clust_seq_id_90_cov_80_rep_seq.fasta',
        'rnacentral': 'rnacentral_active_seq_id_90_cov_80_linclust.fasta',
    }

    # Nucleotide rather than protein sequences. Split out so `doctor` can
    # group them separately — searching a protein target against these
    # needs translated search, not the usual protein-vs-protein path.
    NUCLEOTIDE_DBS = frozenset({'nt_rna', 'rfam', 'rnacentral'})

    # Each preset targets a specific homolog-set use case for BEAK's
    # downstream alignment + conservation chain. Sensitivity floors and
    # iteration counts are chosen against the SCOPe ROC1 benchmark in
    # Kallenborn et al. 2025 (Nat Biotech) — single-pass at -s 5.7/7.5
    # buys little, but 1→2 iterations roughly bumps recall 0.4 → 0.61
    # and 1→3 iterations to ~0.67, the actual lever for distant
    # homologs. ColabFold's 3-iteration MSA pipeline (Mirdita et al.
    # 2022) sets the precedent for E=0.1 in iterative mode.
    #
    # `roc1` is a literature-derived ROC1 estimate for the SCOPe
    # benchmark — descriptive only. It tells the user how much recall
    # they're trading per preset, NOT a per-search measurement (which
    # would need a labelled reference set we don't have).
    PRESETS = {
        'default': {
            'tagline': 'Orthologs and close paralogs',
            'description': (
                'Clean homolog set at MMseqs2 default sensitivity. '
                'ROC1 ≈ 0.39 (Kallenborn et al. 2025, SCOPe).'
            ),
            'roc1': 0.39,
            'params': {
                's': 5.7,
                'e': 0.001,
                'max_seqs': 2000,
                'min_seq_id': 0.20,
                'c': 0.5,
                'cov_mode': 0,
            }
        },
        'close': {
            'tagline': 'Strict orthologs — precision-first',
            'description': (
                'High identity + coverage cut. ROC1 not meaningful '
                '(precision-first; benchmark assumes recall sweep).'
            ),
            'roc1': None,
            'params': {
                's': 5.7,
                'e': 1e-10,
                'max_seqs': 1000,
                'min_seq_id': 0.50,
                'c': 0.7,
                'cov_mode': 0,
            }
        },
        'broad': {
            'tagline': 'Family depth · 2-iter profile search',
            'description': (
                '~50% more recall than single-pass. ROC1 ≈ 0.61 '
                '(2-iteration MMseqs2, SCOPe; Kallenborn et al. 2025).'
            ),
            'roc1': 0.61,
            'params': {
                's': 7.5,
                'e': 0.001,
                'max_seqs': 5000,
                'min_seq_id': 0.20,
                'c': 0.5,
                'cov_mode': 0,
                'num_iterations': 2,
            }
        },
        'twilight': {
            'tagline': 'Remote homologs · 3-iter profile search',
            'description': (
                'Approaches JackHMMER 3-iter (0.685). ROC1 ≈ 0.67 '
                '(SCOPe; Kallenborn et al. 2025). Slowest preset.'
            ),
            'roc1': 0.67,
            'params': {
                's': 7.5,
                'e': 0.1,
                'max_seqs': 5000,
                'min_seq_id': 0.15,
                'c': 0.4,
                'cov_mode': 0,
                'num_iterations': 3,
            }
        },
    }

    @classmethod
    def list_presets(cls) -> pd.DataFrame:
        """List available search presets"""
        preset_info = []
        for name, config in cls.PRESETS.items():
            param_summary = ', '.join(f"{k}={v}" for k, v in config['params'].items())
            preset_info.append({
                'preset': name,
                'description': config['description'],
                'parameters': param_summary
            })
        return pd.DataFrame(preset_info)

    def list_databases(self) -> pd.DataFrame:
        """List available databases on the remote server"""
        db_info = []

        for alias, db_name in self.AVAILABLE_DBS.items():
            db_path = f"{self.DB_BASE_PATH}/{db_name}"

            result = self.conn.run(
                f'if [ -e {db_path} ]; then du -sh {db_path} 2>/dev/null | cut -f1; else echo "NOT_FOUND"; fi',
                hide=True, warn=True
            )

            size = result.stdout.strip()
            exists = size != "NOT_FOUND"

            db_info.append({
                'alias': alias,
                'database_name': db_name,
                'path': db_path,
                'exists': exists,
                'size': size if exists else 'N/A'
            })

        return pd.DataFrame(db_info).sort_values('alias')

    def _list_jobs_extra_columns(self, info: Dict) -> Dict:
        return {'database': info.get('database', '')}

    def submit(self,
           query_file: str,
           database: str,
           job_name: Optional[str] = None,
           preset: Optional[str] = None,
           quiet: bool = False,
           **mmseqs_params) -> str:
        """Submit a new MMseqs2 search job"""
        job_id = str(uuid.uuid4())[:8]

        project_dir = self.create_project(
            job_id=job_id,
            job_type='search',
            name=job_name,
            query_file=query_file
        )

        if not job_name:
            from .naming import generate_readable_name
            job_name = f"search_{generate_readable_name()}"
        remote_job_path = f"{self.remote_job_dir}/{job_id}"

        # Apply preset if specified
        final_params = {}
        if preset:
            if preset not in self.PRESETS:
                available = ', '.join(self.PRESETS.keys())
                raise ValueError(f"Unknown preset '{preset}'. Available: {available}")

            final_params = self.PRESETS[preset]['params'].copy()

        final_params.update(mmseqs_params)

        # Thread cap — MMseqs2 with no `--threads` defaults to every
        # core on the box, which monopolizes a shared remote server.
        # `setdefault` so an explicit per-job override still wins.
        from ..config import get_compute_threads
        final_params.setdefault('threads', get_compute_threads())

        # Resolve database path
        db_path = self._resolve_database(database)

        # Verify database exists
        db_check = self.conn.run(
            f'[ -e {db_path} ] && echo "EXISTS" || echo "NOT_FOUND"',
            hide=True, warn=True
        )

        if db_check.stdout.strip() == "NOT_FOUND":
            available = ", ".join(self.AVAILABLE_DBS.keys())
            raise ValueError(
                f"Database '{database}' not found at {db_path}\n"
                f"Available aliases: {available}\n"
                f"Or provide a full path to a database."
            )

        # Create remote job directory
        self.conn.run(f'mkdir -p {remote_job_path}/tmp', hide=True)

        # Upload query file
        remote_query = f"{remote_job_path}/query.fasta"
        self.conn.put(query_file, remote_query)

        # Format MMseqs2 parameters
        param_str = []
        for k, v in final_params.items():
            param_name = k.replace("_", "-")
            prefix = "-" if len(k) == 1 else "--"
            param_str.append(f'{prefix}{param_name} {v}')
        param_str = ' '.join(param_str)

        job_script = build_search_script(
            remote_job_path, remote_query, db_path, param_str)

        script_path = f"{remote_job_path}/run.sh"
        self.conn.put(
            local=self._write_temp_script(job_script),
            remote=script_path
        )
        self.conn.run(f'chmod +x {script_path}', hide=True)

        result = self.conn.run(
            f'nohup {script_path} > {remote_job_path}/nohup.out 2>&1 & echo $!',
            hide=True
        )
        pid = result.stdout.strip()

        self.conn.run(f'echo {pid} > {remote_job_path}/pid.txt', hide=True)

        with self._mutate_job_db() as db:
            db[job_id] = {
                'job_type': 'search',
                'name': job_name,
                'database': database,
                'database_path': db_path,
                'input_file': str(query_file),
                'remote_path': remote_job_path,
                'submitted_at': datetime.now().isoformat(),
                'status': 'SUBMITTED',
                'pid': pid,
                'preset': preset,
                'parameters': final_params,
            }

        if not quiet:
            print(f"✓ Submitted {job_name} → {database} ({job_id})")

        return job_id

    def ensure_remote_hits_taxonomy(self, job_id: str,
                                    force: bool = False) -> Optional[str]:
        """Ensure hits_taxonomy.tsv exists on the remote for this search.

        For searches submitted before the tax-by-default change, runs
        ``mmseqs convertalis`` with taxonomy format fields against the
        persisted resultDB — no re-search, seconds of compute. Returns
        the absolute remote path, or None if the target DB has no
        taxonomy (the convertalis call failed).

        Args:
            job_id: completed search job id.
            force: if True, re-run convertalis even if the file exists.
        """
        status_info = self.status(job_id)
        if status_info['status'] != 'COMPLETED':
            raise ValueError(
                f"Source search job {job_id} is not COMPLETED "
                f"(status: {status_info['status']})"
            )

        job_db = self._load_job_db()
        remote_path = job_db[job_id]['remote_path']
        remote_tsv = f"{remote_path}/hits_taxonomy.tsv"

        if not force:
            check = self.conn.run(
                f'[ -s {remote_tsv} ] && echo OK || echo MISSING',
                hide=True, warn=True,
            )
            if check.stdout.strip() == 'OK':
                return remote_tsv

        db_path = job_db[job_id].get('database_path')
        if not db_path:
            raise RuntimeError(
                f"Source search job {job_id} has no 'database_path' recorded; "
                f"cannot rebuild hits_taxonomy.tsv."
            )

        print(f"Building hits_taxonomy.tsv for {job_id} on the remote...")
        result = self.conn.run(
            f'mmseqs convertalis '
            f'{remote_path}/queryDB '
            f'{db_path} '
            f'{remote_path}/resultDB '
            f'{remote_tsv} '
            f'--format-output target,taxid,taxname,taxlineage',
            hide=True, warn=True,
        )
        if not result.ok:
            # Target DB has no taxonomy — expected for e.g. pdb_seqres.
            # Leave no file and return None so callers can handle this.
            self.conn.run(f'rm -f {remote_tsv}', hide=True, warn=True)
            print(
                f"  (target DB at {db_path} has no taxonomy — skipping)"
            )
            return None
        return remote_tsv

    def get_hit_taxonomy(self, job_id: str, refresh: bool = False) -> pd.DataFrame:
        """Return per-hit taxonomy for a completed search as a DataFrame.

        Ensures the TSV exists on the remote (building if necessary),
        downloads it to the project dir, parses it, and returns a
        DataFrame indexed by hit accession with the columns:
          taxid, organism, lineage,
          domain, kingdom, phylum, class, order, family, genus, species.

        If the target DB has no taxonomy, returns an empty DataFrame.

        Args:
            job_id: completed search job id.
            refresh: if True, re-run the remote convertalis AND re-download.
        """
        from .taxonomy import parse_lineage_df

        project_dir = self.get_project_dir(job_id)
        if not project_dir:
            project_dir = self.create_project(job_id, 'search')
        local_tsv = project_dir / "hits_taxonomy.tsv"

        if refresh or not local_tsv.exists():
            remote_tsv = self.ensure_remote_hits_taxonomy(job_id, force=refresh)
            if remote_tsv is None:
                return pd.DataFrame()
            self.conn.get(remote_tsv, str(local_tsv))

        # If the remote convertalis silently produced an empty file we
        # still got a local file — treat as no taxonomy.
        if local_tsv.stat().st_size == 0:
            return pd.DataFrame()

        df = pd.read_csv(
            local_tsv, sep='\t',
            names=['target', 'taxid', 'organism', 'lineage'],
            dtype={'taxid': 'Int64'},
        )
        df = df.drop_duplicates(subset='target', keep='first').reset_index(drop=True)
        df = parse_lineage_df(df)
        df = df.set_index('target')
        return df

    def ensure_remote_hits_fasta(self, job_id: str) -> str:
        """Ensure the hits FASTA exists on the remote for this search job.

        Runs `mmseqs createseqfiledb` + `result2flat` if the hits FASTA
        isn't already materialized. Returns the absolute remote path.

        Used by downstream commands (e.g. `beak embeddings --from-job`)
        that want to chain off a completed search without round-tripping
        sequences to the client.
        """
        status_info = self.status(job_id)
        if status_info['status'] != 'COMPLETED':
            raise ValueError(
                f"Source search job {job_id} is not COMPLETED "
                f"(status: {status_info['status']})"
            )

        job_db = self._load_job_db()
        remote_path = job_db[job_id]['remote_path']
        remote_fasta = f"{remote_path}/hits.fasta"

        check = self.conn.run(
            f'[ -f {remote_fasta} ] && echo OK || echo MISSING',
            hide=True, warn=True,
        )
        if check.stdout.strip() == 'OK':
            return remote_fasta

        db_path = job_db[job_id].get('database_path')
        if not db_path:
            raise RuntimeError(
                f"Source search job {job_id} has no 'database_path' recorded; "
                f"cannot rebuild hits.fasta."
            )

        print(f"Building hits.fasta for source job {job_id} on the remote...")
        cmd = f"""
set -e
mmseqs createseqfiledb {db_path} {remote_path}/resultDB {remote_path}/fastaDB
mmseqs result2flat {db_path} {db_path} {remote_path}/fastaDB {remote_fasta} --use-fasta-header
rm -f {remote_path}/fastaDB*
"""
        result = self.conn.run(cmd, hide=True, warn=True)
        if not result.ok:
            raise RuntimeError(
                f"Failed to build hits.fasta on remote for {job_id}:\n"
                f"{result.stderr}"
            )
        return remote_fasta

    def get_results(self,
                job_id: str,
                parse: bool = True,
                download_sequences: bool = False) -> Union[Path, pd.DataFrame, Dict]:
        """
        Download and optionally parse job results

        Args:
            job_id: Job identifier
            parse: If True, return parsed DataFrame; if False, return Path to m8 file
            download_sequences: Also download hit sequences as FASTA

        Returns:
            DataFrame (if parse=True), Path (if parse=False), or Dict (if download_sequences=True)
        """
        status_info = self.status(job_id)
        if status_info['status'] != 'COMPLETED':
            raise ValueError(f"Job not completed (status: {status_info['status']})")

        project_dir = self.get_project_dir(job_id)
        if not project_dir:
            project_dir = self.create_project(job_id, 'search')

        job_db = self._load_job_db()
        remote_path = job_db[job_id]['remote_path']

        # Download m8 results
        m8_file = project_dir / "results.m8"
        if not m8_file.exists():
            self.conn.get(f"{remote_path}/results.m8", str(m8_file))

        # Download log
        log_file = project_dir / "job.log"
        if not log_file.exists():
            self.conn.get(f"{remote_path}/mmseqs.log", str(log_file))

        # Download sequences if requested
        if download_sequences:
            fasta_file = project_dir / "hits.fasta"
            if not fasta_file.exists():
                remote_fasta = self.ensure_remote_hits_fasta(job_id)
                self.conn.get(remote_fasta, str(fasta_file))

                with open(fasta_file) as f:
                    n_seqs = sum(1 for line in f if line.startswith('>'))
                print(f"✓ Downloaded {n_seqs} hit sequences")

        if parse:
            columns = [
                'query', 'target', 'identity', 'alignment_length',
                'mismatches', 'gap_openings', 'q_start', 'q_end',
                't_start', 't_end', 'evalue', 'bit_score'
            ]
            df = pd.read_csv(m8_file, sep='\t', names=columns, comment='#')

            if download_sequences:
                return {'dataframe': df, 'm8': m8_file, 'fasta': fasta_file}
            return df

        if download_sequences:
            return {'m8': m8_file, 'fasta': fasta_file}

        return m8_file


def build_search_script(remote_job_path: str, remote_query: str,
                        db_path: str, param_str: str) -> str:
    """The bash script a search job runs on the remote.

    Writes COMPLETED to status.txt only when results.m8 exists, and FAILED
    on any error (see job_script_preamble). A database MMseqs2 can't
    search, such as a plain FASTA, used to fail inside `| tee` and still
    end up COMPLETED with no results.
    """
    return f"""#!/bin/bash
{job_script_preamble(remote_job_path, cleanup=f"{remote_job_path}/tmp")}
# Job metadata
echo "Job started: $(date)" > {remote_job_path}/status.txt
echo 'RUNNING' >> {remote_job_path}/status.txt

# Create query database
mmseqs createdb {remote_query} {remote_job_path}/queryDB --dbtype 1

# Run MMseqs2 search
mmseqs search \\
  {remote_job_path}/queryDB \\
  {db_path} \\
  {remote_job_path}/resultDB \\
  {remote_job_path}/tmp \\
  {param_str} \\
  2>&1 | tee {remote_job_path}/mmseqs.log

# Convert to m8 format
mmseqs convertalis \\
  {remote_job_path}/queryDB \\
  {db_path} \\
  {remote_job_path}/resultDB \\
  {remote_job_path}/results.m8 \\
  2>&1 | tee -a {remote_job_path}/mmseqs.log

# Also emit per-hit taxonomy when the target is a seqTaxDB. This is a
# pure format conversion on the existing resultDB (~seconds), so it's
# safe to always attempt; non-taxonomy DBs just log a message and skip.
echo "Extracting hit taxonomy (best-effort)..." >> {remote_job_path}/mmseqs.log
mmseqs convertalis \\
  {remote_job_path}/queryDB \\
  {db_path} \\
  {remote_job_path}/resultDB \\
  {remote_job_path}/hits_taxonomy.tsv \\
  --format-output "target,taxid,taxname,taxlineage" \\
  >> {remote_job_path}/mmseqs.log 2>&1 \\
  || echo "(target DB has no taxonomy; skipping hits_taxonomy.tsv)" \\
     >> {remote_job_path}/mmseqs.log

if [ -f {remote_job_path}/results.m8 ]; then
    echo "Job completed: $(date)" >> {remote_job_path}/status.txt
    echo "COMPLETED" >> {remote_job_path}/status.txt
else
    echo "Job failed: $(date) (no results.m8)" >> {remote_job_path}/status.txt
    echo "FAILED" >> {remote_job_path}/status.txt
fi

rm -rf {remote_job_path}/tmp
"""
