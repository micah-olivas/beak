"""Database definitions, the alias maps built from them, and the docs table."""

import runpy
from pathlib import Path

import pytest

from beak.remote.databases import DATABASES
from beak.remote.search import MMseqsSearch
from beak.remote.taxonomy import MMseqsTaxonomy

DOCS = Path(__file__).parents[1] / "docs"


@pytest.mark.parametrize("alias", sorted(DATABASES))
def test_every_database_is_described(alias):
    db = DATABASES[alias]
    assert db.file and db.title and db.contents
    assert db.source.startswith("https://")
    assert db.molecule in ("protein", "nucleotide")


def test_alias_maps():
    assert MMseqsSearch.AVAILABLE_DBS["bfd"] == "bfd_reduced"
    assert MMseqsSearch.NUCLEOTIDE_DBS == {"nt_rna", "rfam", "rnacentral"}
    assert set(MMseqsTaxonomy.AVAILABLE_DBS) == {
        "uniref50", "uniref90", "uniref100", "uniprotkb", "swissprot", "trembl"}


def test_docs_table_lists_every_alias():
    hooks = runpy.run_path(str(DOCS / "hooks.py"))
    page = hooks["on_page_markdown"]((DOCS / "databases.md").read_text())
    assert hooks["MARKER"] not in page
    for alias in DATABASES:
        assert f"| `{alias}` |" in page
