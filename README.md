<div style="display: flex; align-items: top;">
     <img src="misc/icon.png" alt="BEAK icon" align="right" height=200pt/>
     <h1 style="margin: 0;">BEAK</h1>
</div>

**B**iophysical and **E**volutionary **A**nalysis **K**it

A Python toolkit for interpreting protein perturbation experiments in the context of sequence, structure, and environment.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)

---

## Overview

BEAK aligns experimental measurements of proteins to underlying sequence features, allowing joint comparisons against structural, evolutionary, and environmental information.

## Standardization and reproducibility

The tools of a homology workflow are invoked through one interface and run on a shared remote server, so neither the parameters nor the execution environment varies between users or between runs.

- **Standardized, offloaded tool use.** Search (MMseqs2), alignment (Clustal Omega, MAFFT, or MUSCLE), domain scans (HMMER), and embeddings (ESM) are submitted through the same job interface and execute on the remote. Users do not install, configure, or invoke these tools themselves.
- **Named presets.** `beak search --preset {default,close,broad,twilight}` selects a fixed combination of sensitivity, E-value, coverage, and iteration count. A preset name resolves to identical parameters on every invocation. The definitions are in `remote/search.py`; three of the four carry a ROC1 estimate from Kallenborn et al. 2025 (SCOPe).
- **Single config.** Host, user, key, remote job dir, thread cap, and shared Docker service are read from `~/.beak/config.toml`. A shared config file gives every user in a lab the same server and the same defaults.
- **Manifest provenance.** `beak.project.toml` records the remote `job_id` and `last_updated` for every layer, so each derived artefact traces back to the job that produced it.
- **Reuse and dry-run.** `--reuse` returns an existing job when its inputs (file contents and parameters) match, instead of launching a duplicate. `--dry-run` prints the submission plan without submitting it.
- **Target-centric coordinates.** Every layer keys to the target's native residue numbering, so conservation, structure, and comparative scores from independently built sets line up directly.

## Installation

Development uses [uv](https://docs.astral.sh/uv/), which installs Python 3.11, manages the project venv, and resolves dependencies from the committed `uv.lock`:

```bash
git clone https://github.com/micah-olivas/beak.git
cd beak
uv sync --extra dev         # creates .venv/ and installs beak editable; drop --extra dev for runtime-only
uv run beak --help          # run any command; uv resolves the project venv automatically
```

`uv run <cmd>` needs no activation. If you prefer, `source .venv/bin/activate` once and then call `beak` directly.

Or install with pip into an environment you manage yourself:

```bash
pip install -e ".[dev]"     # drop [dev] for a runtime-only install
```

### Requirements

- Python 3.8+ (uv installs and pins 3.11 automatically; pip users supply their own interpreter)
- SSH access to a remote server with bioinformatics tools installed (for remote steps only; analysis, import, and export work offline)
- Core dependencies (`pandas`, `biopython`, `fabric`, `click`, `rich`, `textual`, `torch`, ...) install automatically

## Remote setup

Configure the remote connection, then verify it:

```bash
beak config init     # interactive: host, user, SSH key, remote job dir → ~/.beak/config.toml
beak doctor          # report reachable tools, databases, and disk usage on the remote
```

BEAK auto-detects an SSH key at `~/.ssh/id_ed25519` or `~/.ssh/id_rsa`. Against an existing shared BEAK server, these two commands complete the setup.

Tools expected on the remote:

| Tool                                                    | Used by                                  |
| ------------------------------------------------------- | ---------------------------------------- |
| [MMseqs2](https://github.com/soedinglab/MMseqs2)        | sequence search, LCA taxonomy            |
| [Clustal Omega](http://www.clustal.org/omega/) / MAFFT / MUSCLE | multiple sequence alignment      |
| [IQ-TREE](http://www.iqtree.org/)                       | phylogenetic trees                       |
| [HMMER3](http://hmmer.org/)                             | Pfam domain scans (`beak pfam`)          |

### Search databases

MMseqs2 searches (`beak search --db <alias>`) resolve a short alias to a database on the remote. Which of these are present depends on the server. `beak doctor` reports availability and disk usage, and `MMseqsSearch(...).list_databases()` lists them programmatically.

| Alias         | Database        | Contents                                             | Taxonomy |
| ------------- | --------------- | ---------------------------------------------------- | -------- |
| `uniref90`    | UniRef90        | UniProt clustered at 90% identity (default choice)   | ✓        |
| `uniref50`    | UniRef50        | UniProt clustered at 50% identity (broader, smaller) | ✓        |
| `uniref100`   | UniRef100       | UniProt clustered at 100% identity                   | ✓        |
| `uniprotkb`   | UniProtKB       | Full UniProt (Swiss-Prot + TrEMBL)                   | ✓        |
| `swissprot`   | Swiss-Prot      | Reviewed, manually curated proteins                  | ✓        |
| `trembl`      | TrEMBL          | Unreviewed, automatically annotated proteins         | ✓        |
| `bfd`         | BFD             | Big Fantastic Database; metagenomic, remote homologs | —        |
| `gtdb`        | GTDB            | Genome Taxonomy Database; bacterial/archaeal genomes | —        |
| `pdb_seqres`  | PDB seqres      | Sequences of PDB structure entries                   | —        |
| `nt_rna`      | nt (RNA)        | NCBI nucleotide, RNA subset                          | —        |
| `rfam`        | Rfam            | RNA family reference sequences                       | —        |
| `rnacentral`  | RNAcentral      | Non-coding RNA sequences                             | —        |

The **Taxonomy** column marks databases usable with `beak taxonomy --db <alias>` for MMseqs2 LCA assignment. Only the UniProt-derived protein databases carry the taxonomy annotations LCA needs. Any alias can also be given as a full remote path to a database not listed here.

Optional remote setup, for `beak pfam`:

```bash
beak setup pfam              # download + index the Pfam-A HMM DB (~5 GB)
beak setup pfam --system     # shared, world-readable install (requires sudo on the remote)
```

ESM embeddings run in a Docker container on the remote. Each user deploys their own by default. A single service can be shared across a lab by setting a common directory with `beak config set docker.service_dir /srv/beak_docker` (users must be in the `docker` group).

## Package structure

```
src/beak/
├── cli/            # Click + Rich CLI, one module per command group
├── project/        # BeakProject: the on-disk, target-centric analysis hub
├── remote/         # Fabric SSH job managers (search, align, embeddings,
│                   #   taxonomy, hmmer, pipeline) + BeakSession
├── api/            # REST clients (UniProt, PDBe SIFTS, AlphaFold)
├── alignments/     # alignment cache (FASTA→npz), conservation, PSSM formatting
├── analysis/       # comparative PSSMs (group / differential)
├── structures/     # per-residue pLDDT/SASA/contacts/SS, alignment↔PDB mapping
├── viz/            # PSSM logos, ChimeraX export
├── tui/            # Textual TUI (browse projects, layers, alignments, taxonomy)
├── embeddings.py   # embedding loaders + PCA cache
├── temperature.py  # organism → growth-temperature annotation (Enqvist dataset)
├── sequence.py     # FASTA parsing, sequence properties
├── config.py       # ~/.config/beak/config.toml read/write
└── datasets/       # auto-downloaded reference data
```

## Usage

### Projects

A project is a directory at `~/.beak/projects/<name>/`. It anchors on one protein sequence and accumulates layers (homolog sets, taxonomy, structure, conservation), each keyed back to the target's residue positions.

```bash
beak project init my_kinase --uniprot P00533     # from a UniProt accession
beak project init my_kinase --sequence target.fasta   # or a local FASTA
beak project list                                  # all projects, with status + size
beak project status my_kinase                      # which layers are populated / stale
beak ui                                            # browse and build projects in the TUI
```

`beak ui` opens the Textual interface, which covers most project work: adding homolog sets, inspecting alignments and taxonomy, running comparative analyses, and submitting remote jobs.

### Remote building blocks

`BeakSession` is the entry point for scripting remote jobs. It opens one SSH connection and fans it out to per-job-type managers, all reading defaults from `~/.beak/config.toml`.

```python
from beak.remote import BeakSession

bk = BeakSession()                                 # or BeakSession(host=..., user=...)

job = bk.search.submit("query.fasta", database="uniref90", e=0.001, threads=8)
bk.search.wait(job)
hits = bk.search.get_results(job)                  # pandas DataFrame

# Pfam domain scan (synchronous)
for hit in bk.hmmer.scan("query.fasta"):
    print(hit["pfam_id"], hit["pfam_name"], hit["i_evalue"])
```

Individual managers (`MMseqsSearch`, `MMseqsTaxonomy`, `ClustalAlign`, `ESMEmbeddings`, `HmmerScan`, `Pipeline`) are also importable directly from `beak.remote`.

### Pipelines

Chain search → taxonomy → align → tree into a single remote job:

```python
from beak.remote import Pipeline

pipe = Pipeline(host="your-server.edu", user="your_username")
pipe.search("query.fasta", database="uniref90", e=0.001) \
    .taxonomy(database="uniref90") \
    .align(threads=4) \
    .tree(bootstrap=1000)

job_id = pipe.execute(job_name="my_analysis")
pipe.print_detailed_status(job_id)                 # per-step progress
alignment = pipe.get_step_results(job_id, step_number=3)
```

Steps can be made conditional on hit counts:

```python
pipe.search("query.fasta", database="uniref90") \
    .if_min_hits(10).then("taxonomy", database="uniref90") \
    .if_max_hits(1000).then("align") \
    .tree()
```

### Command-line jobs

Every remote step is also a top-level command. Jobs run asynchronously; state is tracked in `~/.beak/jobs.json`.

```bash
beak search query.fasta --db uniref90 --preset broad   # submit a search
beak jobs                                               # list jobs, auto-refresh
beak status <job_id> --watch                            # follow one job
beak log <job_id> --follow                              # tail its remote log
beak results <job_id> --parse                           # pull results as a DataFrame

beak pfam query.fasta --uniprot --taxonomy              # scan domains, fetch UniProt hits
beak structures P00533 --source alphafold               # download structures
beak features model.cif --format parquet                # per-residue structural features
```

## Agentic workflows

An LLM agent operating on a BEAK project reads the same `~/.beak/config.toml` and the same project manifest a person does. Agent-launched jobs inherit the same server, tools, thread caps, and presets, so a run started by an agent is configured identically to one started interactively.

Every agent-relevant command accepts `--json`:

```bash
beak doctor --json                                   # {ok, tools, databases, disk, load}; gate on .ok
beak search query.fasta --db uniref90 --preset broad --json --wait --reuse
# -> {"job_id": "a1b2c3d4", "status": "COMPLETED"}   # exit 0 if COMPLETED, nonzero on failure
beak results a1b2c3d4 --json                         # {results_path: ...}
```

`--wait` blocks to a terminal state and sets the exit code, so an agent branches on `$?` instead of parsing tables. `--reuse` prevents a retried step from submitting a duplicate search. `--dry-run` validates the plan without connecting. `beak doctor --json` reports server load, which an agent can use to throttle itself on shared compute. [AGENTS.md](AGENTS.md) has the full contract: the machine-mode loop, job-state surfaces, exit codes, and shared-server etiquette.

## Citation

If you use BEAK in your research, please cite:

```
[Citation information coming soon]
```

## License

MIT License. See [LICENSE](LICENSE).

## Contributing

Contributions welcome. Please open an issue or submit a pull request.
