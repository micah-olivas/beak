# Command line

Run any command with `--help` to see all of its options.

## Projects

A project holds the data for one protein, in `~/.beak/projects/<name>/`.

```bash
beak project init my_kinase --uniprot P00533          # from a UniProt accession
beak project init my_kinase --sequence target.fasta   # or from a FASTA file
beak project list
beak project status my_kinase
beak ui
```

Use `beak ui` to add homolog sets, view alignments and taxonomy, and submit jobs for a project.

## Remote jobs

| Command | Job |
| --- | --- |
| `beak search` | homology search with MMseqs2 |
| `beak taxonomy` | taxonomy assignment with MMseqs2 |
| `beak align` | alignment with Clustal Omega (default), MAFFT, or MUSCLE |
| `beak embeddings` | ESM embeddings |

These commands return a job ID right away. The job keeps running on the server if you disconnect.

```bash
beak search query.fasta --db uniref90 --preset broad
beak jobs                        # list jobs
beak status <job_id> --watch     # follow progress
beak log <job_id> --follow       # follow the log
beak results <job_id>            # download results
beak cancel <job_id>
```

Options shared by all four:

| Option | Effect |
| --- | --- |
| `--wait` | wait for the job to finish, reconnecting if the connection drops |
| `--reuse` | return an existing job with the same inputs instead of starting another |
| `--dry-run` | check the inputs and show the plan without connecting |
| `--json` | print JSON for use in scripts |

## Search presets

| Preset | Use for | Sensitivity | E-value | Min. identity | Min. coverage | Iterations | Max. hits |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `default` | orthologs and close paralogs | 5.7 | 0.001 | 20% | 50% | 1 | 2,000 |
| `close` | strict orthologs | 5.7 | 1e-10 | 50% | 70% | 1 | 1,000 |
| `broad` | wider coverage of a family | 7.5 | 0.001 | 20% | 50% | 2 | 5,000 |
| `twilight` | remote homologs; slowest | 7.5 | 0.1 | 15% | 40% | 3 | 5,000 |

## Domains and structures

```bash
beak pfam query.fasta                              # Pfam domains in a sequence
beak pfam query.fasta --uniprot --taxonomy         # and UniProt proteins that share them
beak structures P00533 --source alphafold          # download structures
beak features model.cif --format parquet           # per-residue structural features
```

`beak pfam` runs on the server and waits for the result. `beak structures` and `beak features` run on your computer.
