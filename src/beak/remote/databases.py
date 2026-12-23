"""Sequence databases beak knows by alias.

The only place aliases, file names and descriptions are defined. The search
and taxonomy managers build their alias maps from it, and `docs/hooks.py`
renders it as the table on the docs Databases page. That hook runs this file
without installing beak, so keep it to the standard library.
"""

from typing import Dict, NamedTuple


class Database(NamedTuple):
    file: str          # name under RemoteJobManager.DB_BASE_PATH
    title: str
    contents: str
    source: str        # upstream home page
    molecule: str = 'protein'   # or 'nucleotide'
    taxonomy: bool = False      # accepted as an alias by `beak taxonomy`

    @property
    def is_fasta(self) -> bool:
        """True when the alias names a FASTA, which MMseqs2 can't search."""
        return self.file.endswith(('.fasta', '.fa'))


_UNIREF = 'https://www.uniprot.org/help/uniref'
_UNIPROTKB = 'https://www.uniprot.org/help/uniprotkb'

DATABASES: Dict[str, Database] = {
    # Converted from AlphaFold 3's FASTA with `mmseqs createdb`.
    'bfd': Database(
        'bfd_reduced', 'BFD (reduced)',
        'Reduced Big Fantastic Database distributed with AlphaFold; '
        'includes metagenomic sequences',
        'https://bfd.mmseqs.com'),
    'gtdb': Database(
        'GTDB', 'GTDB',
        'Proteins from Genome Taxonomy Database bacterial and archaeal genomes',
        'https://gtdb.ecogenomic.org'),
    'swissprot': Database(
        'swissprot', 'Swiss-Prot',
        'Reviewed, manually annotated UniProtKB entries',
        _UNIPROTKB, taxonomy=True),
    'trembl': Database(
        'TrEMBL', 'TrEMBL',
        'Unreviewed, automatically annotated UniProtKB entries',
        _UNIPROTKB, taxonomy=True),
    'uniprotkb': Database(
        'UniProtKB', 'UniProtKB', 'Swiss-Prot and TrEMBL combined',
        _UNIPROTKB, taxonomy=True),
    'uniref100': Database(
        'UniRef100', 'UniRef100',
        'UniProt sequences with identical entries and fragments merged',
        _UNIREF, taxonomy=True),
    'uniref90': Database(
        'UniRef90', 'UniRef90', 'UniRef100 clustered at 90% identity',
        _UNIREF, taxonomy=True),
    'uniref50': Database(
        'uniref50', 'UniRef50', 'UniRef90 clustered at 50% identity',
        _UNIREF, taxonomy=True),
    'nt_rna': Database(
        'nt_rna_2023_02_23_clust_seq_id_90_cov_80_rep_seq.fasta', 'NT (RNA)',
        'RNA subset of NCBI NT, clustered at 90% identity and 80% coverage',
        'https://www.ncbi.nlm.nih.gov/nucleotide/', molecule='nucleotide'),
    'pdb_seqres': Database(
        'pdb_seqres_2022_09_28.fasta', 'PDB seqres',
        'Sequences of PDB entries, 2022-09-28 snapshot',
        'https://www.rcsb.org'),
    'rfam': Database(
        'rfam_14_9_clust_seq_id_90_cov_80_rep_seq.fasta', 'Rfam 14.9',
        'RNA family sequences, clustered at 90% identity and 80% coverage',
        'https://rfam.org', molecule='nucleotide'),
    'rnacentral': Database(
        'rnacentral_active_seq_id_90_cov_80_linclust.fasta', 'RNAcentral',
        'Non-coding RNA, clustered at 90% identity and 80% coverage',
        'https://rnacentral.org', molecule='nucleotide'),
}
