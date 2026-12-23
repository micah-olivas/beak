<div style="display: flex; align-items: top;">
     <img src="misc/icon.png" alt="BEAK icon" align="right" height=200pt/>
     <h1 style="margin: 0;">BEAK</h1>
</div>

**B**iophysical and **E**volutionary **A**nalysis **K**it

A toolkit to harmonize experimental measurements of proteins with evolutionary, structural, and environmental context.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)

**[Documentation](https://micah-olivas.github.io/beak/)**

## Overview

BEAK collects what is known about each residue of a protein: conservation, homologs and their taxonomy, growth temperature, and structure. Everything is numbered by the protein's own sequence, so measurements at a given position can be matched to it. Measurements can be imported from a CSV.

Homology searches, alignments, and ESM embeddings run on a remote server over SSH. Everyone using the server gets the same tools, databases, and search presets without installing them locally.

## Installation

```bash
git clone https://github.com/micah-olivas/beak.git
cd beak
uv sync                      # or: pip install -e .
source .venv/bin/activate    # uv only
```

You need Python 3.8 or later ([uv](https://docs.astral.sh/uv/) installs 3.11 for you). Remote jobs also need SSH access to a server with the [required tools](https://micah-olivas.github.io/beak/setup/).

## Quick start

```bash
beak config init                                # connect to your server
beak doctor                                     # check its tools and databases

beak project init my_kinase --uniprot P00533    # start a project from a UniProt entry
beak ui                                         # open it in the terminal interface
```

Jobs can also be run directly:

```bash
beak search query.fasta --db uniref90
beak status <job_id> --watch
beak results <job_id>
```

## Documentation

- [Server setup](https://micah-olivas.github.io/beak/setup/)
- [Command line](https://micah-olivas.github.io/beak/command-line/)
- [Databases](https://micah-olivas.github.io/beak/databases/)
- [Experimental data](https://micah-olivas.github.io/beak/experimental-data/)
- [Python API](https://micah-olivas.github.io/beak/python/)
- [Tutorial notebooks](tutorials/)
- [Using BEAK with an AI agent](AGENTS.md)

## Citation

Citation information is coming soon.

## Contributing

Issues and pull requests are welcome. To run the tests:

```bash
uv sync --extra dev
uv run pytest tests/
```

## License

MIT. See [LICENSE](LICENSE).
