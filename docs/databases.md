# Databases

`beak search` and `beak taxonomy` run MMseqs2 against databases stored on the remote server, in `/srv/protein_sequence_databases`. The `--db` option accepts:

- **An alias** from the tables below, such as `uniref90`.
- **A name** in that directory, such as `my_database`.
- **A full path** on the server, such as `/data/my_database`.

```bash
beak search query.fasta --db uniref90
beak search query.fasta --db /data/my_database
```

## Supported aliases

<!-- database-table -->

The last column is the file each alias points to. MMseqs2 can't search a FASTA directly, so those aliases need [an extra step](#databases-distributed-as-fasta).

## Choosing a database

| Goal | Database |
| --- | --- |
| General homolog search | `uniref90`, the default in the terminal interface |
| More divergent homologs, with fewer near-identical hits | `uniref50` |
| Metagenomic sequences | `bfd` |
| Well-annotated proteins, or a quick test | `swissprot` |
| Every UniProtKB entry, without clustering | `uniprotkb` |

For scale, these are the sequence counts in recent releases:

| Database | Release | Sequences |
| --- | --- | ---: |
| Swiss-Prot | UniProt 2025_03 | 573,661 |
| BFD (reduced) | AlphaFold 3 download, v3.0 | 65,984,053 |
| UniRef50 | UniProt 2025_02 | 69,488,478 |
| UniRef90 | UniProt 2025_02 | 205,738,716 |
| TrEMBL | UniProt 2025_03 | 253,061,697 |
| UniProtKB | UniProt 2025_03 | 253,635,358 |

## Checking what is installed

```bash
beak doctor        # status, date, index, and taxonomy
beak databases     # file sizes
```

The Status column in `beak doctor` shows:

| Status | Meaning |
| --- | --- |
| `OK` | MMseqs2 has the files it needs to search the database |
| `fasta` | Not converted yet; see [Databases distributed as FASTA](#databases-distributed-as-fasta) |
| `incomplete` | The download or conversion didn't finish; install it again |
| `empty` | The database has no sequences; install it again |
| `--` | Not installed |

The check looks for a `.dbtype` file and a non-empty `.index` file beside the database. It doesn't run a search. To check by hand on the server:

```bash
cd /srv/protein_sequence_databases
ls -l UniRef90.dbtype
wc -l UniRef90.index     # number of sequences
```

## Installing a database

Run these commands on the server, in the database directory. Check free disk space first: the UniRef90 sequence file alone is 71 GB, not counting headers, taxonomy, or an index.

### Databases MMseqs2 can download

`mmseqs databases` downloads and converts a database, including its taxonomy. The output name must match the one BEAK expects:

```bash
mmseqs databases UniRef90             UniRef90   tmp
mmseqs databases UniRef50             uniref50   tmp
mmseqs databases UniRef100            UniRef100  tmp
mmseqs databases UniProtKB            UniProtKB  tmp
mmseqs databases UniProtKB/Swiss-Prot swissprot  tmp
mmseqs databases UniProtKB/TrEMBL     TrEMBL     tmp
mmseqs databases GTDB                 GTDB       tmp
```

### Databases distributed as FASTA

`bfd`, `pdb_seqres`, `nt_rna`, `rfam`, and `rnacentral` use files from the [AlphaFold 3 database download](https://github.com/google-deepmind/alphafold3/blob/main/fetch_databases.sh). They must be converted before MMseqs2 can search them.

The `bfd` alias points to the converted database:

```bash
mmseqs createdb bfd-first_non_consensus_sequences.fasta bfd_reduced
```

The other four aliases point to the original FASTA, so searching by alias fails. Convert the file under a new name, then search by that name:

```bash
mmseqs createdb pdb_seqres_2022_09_28.fasta pdb_seqres_db    # on the server
beak search query.fasta --db pdb_seqres_db                   # on your computer
```

## Indexing

Without a precomputed index, MMseqs2 builds one in memory at the start of every search. For a large database that is searched often, build it once:

```bash
mmseqs createindex UniRef90 tmp --threads 16
```

`beak doctor` shows each index as a build date, `none`, `incomplete`, or `stale`. A stale index is older than its database and should be rebuilt.

## Taxonomy

`beak taxonomy` assigns each sequence the lowest common ancestor of its matches. It needs a database with taxonomy files, which `beak doctor` marks `taxonomy` in the Notes column. An alias marked `yes` above still needs those files on the server.

`gtdb` isn't an alias for `beak taxonomy`. If GTDB is installed with taxonomy, use its file name:

```bash
beak taxonomy hits.fasta --db GTDB
```

## Nucleotide databases

BEAK always treats the query as protein. Searching with a DNA or RNA query isn't supported.

## Adding an alias

Aliases are defined in [`src/beak/remote/databases.py`](https://github.com/micah-olivas/beak/blob/main/src/beak/remote/databases.py). A new entry there is available to `beak search`, the terminal interface, `beak doctor`, and the tables on this page. Set `taxonomy=True` to accept it in `beak taxonomy` too.
