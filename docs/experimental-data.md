# Experimental data

Import measurements from a CSV with one row per protein:

```bash
beak project import my_kinase kinetics.csv --values kcat,KM --unit kcat=1/s --unit KM=uM
```

`--values` names the columns that hold measurements. Add `--dry-run` to check the file without importing it. You can also import a file from `beak ui`.

## Describing each protein

Use whichever columns suit your data. One file can mix them.

| Protein | Columns to fill in |
| --- | --- |
| Mutant of the project's target | `mutation`: `A123G`, or `A123G/L45F` for several |
| The target itself | `mutation`: `WT` |
| Protein in UniProt | `accession` |
| Mutant of another protein | `mutation`, and `parent` or `accession` |
| Anything else | `sequence`; add `parent` to have its mutations listed |

`parent` can be a UniProt accession, or a `name` used in this file or an earlier one. For example:

```text
name,mutation,sequence,accession,parent,kcat,kcat_sd,replicate
,WT,,,,12.1,0.6,1
,A123G,,,,3.4,0.2,1
,A123G/L45F,,,,<0.01,,1
ortholog,,,P12345,,8.8,0.5,1
,S20A,,,ortholog,6.1,0.4,1
```

A position column and a residue column (`pos` and `sub`) also work. If your columns have other names, say which is which:

```bash
beak project import my_kinase kinetics.csv --values kcat --column mutation=Substitution
```

## Checks

Every mutation is checked against its parent sequence. If any row has a problem, BEAK lists the lines and imports nothing:

```text
line 7: A123G expects A at position 123, but the parent has L
```

If your numbering is shifted, use `--offset`. For example, `--offset -20` reads position 123 as 103.

Stop codons, insertions, and deletions can't be written as mutations. Give the full sequence instead.

## Values

- **Limits:** `<0.01` and `>100` are stored as limits.
- **Not determined:** write `n.d.` to record that a value was attempted. Blank cells are left out.
- **Errors:** a column named after the measurement is picked up automatically, such as `kcat_sd`, `kcat_sem`, or `kcat_error`.
- **Replicates:** put the replicate number in a `replicate` column.
- **Other columns** are kept with each measurement, such as pH or date.

Details shared by the whole experiment go on the command line:

```bash
beak project import my_kinase kinetics.csv --values kcat --condition temperature=25C --construct "N-terminal His6"
```

## Non-canonical residues

Write the residue's code after the position, such as `A123aha`, or in brackets within a full sequence, such as `MAG[AHA]L`. Supported residues are listed in [`residues.py`](https://github.com/micah-olivas/beak/blob/main/src/beak/project/residues.py), and adding one takes a single line.

## How it's stored

Each unique sequence is stored once per project, with an ID made from the sequence itself. Measurements refer to that ID, so data on the same protein lines up across experiments, whatever it's called in each file.

Leave tags out of full sequences and record them with `--construct`. A sequence that includes a tag gets a different ID.

```python
from beak.project import BeakProject

project = BeakProject.load("my_kinase")
library = project.library()              # one row per unique sequence
data = project.measurements()            # one row per measured value
data = data.merge(library, on="sequence_id")
```

Importing an experiment under the same name replaces it. The original CSV is kept in the project.

Matching orthologs to the target's numbering isn't available yet.
