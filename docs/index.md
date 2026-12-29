# BEAK

BEAK (Biophysical and Evolutionary Analysis Kit) is a toolkit to harmonize experimental measurements of proteins with evolutionary, structural, and environmental context.

Searches, alignments, and embeddings run on a remote server over SSH. Results are stored locally in a project, keyed to the residue numbering of one target protein.

## Install

BEAK uses [uv](https://docs.astral.sh/uv/) to manage Python and its dependencies.

```bash
git clone https://github.com/micah-olivas/beak.git
cd beak
uv sync
```

The commands below assume the environment is active (`source .venv/bin/activate`). Otherwise, prefix them with `uv run`.

## Connect to a server

```bash
beak config init     # host, user, SSH key, remote job directory
beak doctor          # tools, databases, and disk space on the server
```

Settings are saved in `~/.beak/config.toml`.

## Create a project

```bash
beak project init my_kinase --uniprot P00533
beak ui
```

`beak ui` opens the terminal interface, where homolog sets, alignments, and other layers are added to the project.

## Run a search from the command line

```bash
beak search query.fasta --db uniref90 --preset default
beak status <job_id> --watch
beak results <job_id>
```

[Databases](databases.md) lists the values `--db` accepts.

## More documentation

- [Server setup](setup.md): connecting to a server, and what it needs
- [Command line](command-line.md): projects, jobs, and search presets
- [Databases](databases.md): choosing, installing, and indexing databases
- [Experimental data](experimental-data.md): importing your measurements
- [Python API](python.md): jobs and pipelines from Python
- [AGENTS.md](https://github.com/micah-olivas/beak/blob/main/AGENTS.md): using BEAK with an AI agent
