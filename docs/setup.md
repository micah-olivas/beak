# Server setup

BEAK runs searches, alignments, and embeddings on a remote server over SSH. If your lab already has a BEAK server, you only need to connect to it.

## Connect

```bash
beak config init     # host, user, SSH key, remote job directory
beak doctor          # check tools, databases, disk space, and load
```

Settings are saved in `~/.beak/config.toml`. BEAK looks for an SSH key at `~/.ssh/id_ed25519` or `~/.ssh/id_rsa` if you don't choose one.

To view or change a setting later:

```bash
beak config show
beak config set connection.host your-server.edu
```

## Tools

These need to be installed on the server:

| Tool | Used for |
| --- | --- |
| [MMseqs2](https://github.com/soedinglab/MMseqs2) | sequence search and taxonomy |
| [Clustal Omega](http://www.clustal.org/omega/), MAFFT, or MUSCLE | alignment |
| [IQ-TREE](http://www.iqtree.org/) | phylogenetic trees |
| [HMMER3](http://hmmer.org/) | Pfam domain scans |
| [Docker](https://www.docker.com/) | ESM embeddings |

## Databases

See [Databases](databases.md) for the sequence databases. `beak pfam` needs Pfam-A, which BEAK can install:

```bash
beak setup pfam              # in your home directory on the server
beak setup pfam --system     # for everyone; may need sudo
```

## Embeddings

ESM runs in a Docker container on the server, so your account must be in its `docker` group. By default, each user gets their own copy. To share one, have everyone set the same directory:

```bash
beak config set docker.service_dir /srv/beak_docker
```
