"""Sequence IDs, mutation parsing, and importing measurements."""

import asyncio
import json

import pytest
from click.testing import CliRunner

from beak.cli import main
from beak.project import BeakProject, BeakProjectError
from beak.project.experiments import parse_value
from beak.project.residues import NONCANONICAL
from beak.project.sequences import (
    STANDARD, format_mutations, format_sequence, parse_mutations, parse_sequence,
    sequence_id,
)

TARGET = "MAEGNTLISV"
ORTHOLOG = "MSEGDTLLSVK"


def no_fetch(accession):
    raise AssertionError(f"unexpected download of {accession}")


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setattr("beak.project.project.PROJECTS_DIR", tmp_path / "projects")
    fasta = tmp_path / "t.fasta"
    fasta.write_text(f">sp|P00001|TEST_HUMAN Test OS=Homo sapiens\n{TARGET}\n")
    return BeakProject.init("demo", sequence_file=str(fasta))


@pytest.fixture
def load(project, tmp_path):
    def run(text, name="exp", values=("kcat",), **options):
        path = tmp_path / "data.csv"
        path.write_text(text)
        options.setdefault("fetch", no_fetch)
        return project.import_experiment(path, name, values, **options)
    return run


def by_sequence(project):
    return project.library().set_index("sequence")


# ---- sequences ----

def test_id_is_fixed():
    # IDs are stored in projects, so this value must never change.
    assert sequence_id("MAEGNTLISV") == "seq_012105385c3d"


def test_noncanonical_residues_get_their_own_id():
    texts = ["GAL", "G[AHA]L", "G[BPA]L"]
    assert len({sequence_id(format_sequence(parse_sequence(t))) for t in texts}) == 3
    assert format_sequence(parse_sequence("g[aha]l")) == "G[AHA]L"


def test_residue_codes_are_unambiguous():
    spellings = [s.upper() for code, (_, others) in NONCANONICAL.items()
                 for s in (code, *others)]
    assert len(set(spellings)) == len(spellings)
    assert not set(spellings) & STANDARD
    assert all(code == code.upper() and code.isalnum() for code in NONCANONICAL)


@pytest.mark.parametrize("text,expected", [
    ("A2G", "A2G"), ("p.Ala2Gly", "A2G"), ("a2g", "A2G"),
    ("L7F/A2G", "A2G/L7F"), ("A2G:L7F", "A2G/L7F"), ("A2G, L7F", "A2G/L7F"),
    ("A2aha", "A2AHA"), ("A2pBpa", "A2BPA"), ("A2[AHA]", "A2AHA"),
])
def test_mutation_formats(text, expected):
    assert format_mutations(parse_mutations(text)) == expected


@pytest.mark.parametrize("text", ["A2", "2G", "A2X", "A2*", "A2zzz", "A2G/A2L", ""])
def test_bad_mutations(text):
    with pytest.raises(ValueError):
        parse_mutations(text)


def test_values():
    assert parse_value("1.5") == (1.5, "")
    assert parse_value("< 0.01") == (0.01, "<")
    assert parse_value("n.d.") == (None, "nd")
    assert parse_value("") is None and parse_value("NA") is None
    for bad in ("fast", "inf", "<nan"):
        with pytest.raises(ValueError):
            parse_value(bad)


# ---- import ----

def test_mutants_and_wild_type(project, load):
    summary = load("mutation,kcat\nWT,10\nA2G,5\nA2G/L7F,1\nA2aha,3\n")
    assert summary["kinds"] == {"single mutant": 2, "wild type": 1, "multi-mutant": 1}
    lib = by_sequence(project)
    assert lib.loc["MGEGNTFISV", "mutations"] == "A2G/L7F"
    assert lib.loc["M[AHA]EGNTLISV", "kind"] == "single mutant"
    assert lib.loc[TARGET, "accession"] == "P00001"
    assert set(lib["parent_id"]) == {"", sequence_id(TARGET)}


def test_same_protein_joins_across_experiments(project, load):
    load("mutation,kcat\nA2G,5\n", name="a")
    summary = load("name,sequence,Tm\nmy_mutant,MGEGNTLISV,55\n", name="b", values=("Tm",))
    assert summary["n_new_sequences"] == 0
    data = project.measurements()
    assert data["sequence_id"].nunique() == 1 and set(data["experiment"]) == {"a", "b"}
    row = by_sequence(project).loc["MGEGNTLISV"]
    assert row["names"] == "my_mutant" and row["mutations"] == "A2G"


def test_explicit_sequence_is_described_from_its_parent(project, load):
    load(f"sequence,parent,kcat\nMGEGNTLISV,WT,5\n{ORTHOLOG},,2\n")
    lib = by_sequence(project)
    assert lib.loc["MGEGNTLISV", "mutations"] == "A2G"
    assert lib.loc[ORTHOLOG, "kind"] == "other"


def test_orthologs_and_their_mutants(project, load):
    downloads = []

    def fetch(accession):
        downloads.append(accession)
        return ORTHOLOG
    load("uniprot,mutation,parent,kcat\nP12345,,,4\nP12345,S2A,,3\n,D5N,P12345,2\n",
         fetch=fetch)
    assert downloads == ["P12345"]
    lib = by_sequence(project)
    assert lib.loc[ORTHOLOG, "kind"] == "wild type"
    assert lib.loc["MAEGDTLLSVK", "parent_id"] == sequence_id(ORTHOLOG)
    # A second import uses the stored sequence.
    load("uniprot,kcat\nP12345,4\n", name="again")


def test_parent_can_be_defined_later_in_the_file(project, load):
    load(f"name,sequence,mutation,parent,kcat\nm,,S2A,Ec,1\nEc,{ORTHOLOG},,,2\n")
    assert by_sequence(project).loc["MAEGDTLLSVK", "parent_id"] == sequence_id(ORTHOLOG)
    # Rows keep the order of the file.
    assert list(project.measurements()["value"]) == [1, 2]


def test_position_and_residue_columns(project, load):
    load("pos,sub,kcat\n2,G,5\n7,F,3\n2,WT,9\n")
    assert set(by_sequence(project)["mutations"]) == {"", "A2G", "L7F"}


def test_offset(project, load):
    load("mutation,kcat\nA102G,5\n", offset=-100)
    assert "A2G" in set(by_sequence(project)["mutations"])


def test_measurement_details(project, load):
    load("mutation,kcat,kcat_sd,KM,replicate,pH\n"
         "A2G,5,0.5,<0.1,1,7.5\nA2G,n.d.,,,2,8.0\nL7F,,,,1,7.5\n",
         values=("kcat", "KM"), units={"kcat": "1/s"},
         conditions={"temperature": "25 C"}, construct="His6")
    data = project.measurements("exp")
    assert len(data) == 3                      # blanks aren't stored
    first, km, nd = (data.iloc[i] for i in range(3))
    assert (first["value"], first["error"], first["error_type"], first["unit"]) == (5, 0.5, "sd", "1/s")
    assert (km["value"], km["limit"]) == (0.1, "<")
    assert nd["limit"] == "nd" and nd["value"] != nd["value"] and nd["pH"] == "8.0"
    assert "MAEGNTFISV" not in by_sequence(project).index
    entry = project.manifest()["experiments"][0]
    assert entry["conditions"] == {"temperature": "25 C"} and entry["construct"] == "His6"
    assert (project.path / entry["file"]).exists()


def test_bad_rows_are_listed_and_nothing_is_written(project, load):
    with pytest.raises(BeakProjectError) as e:
        load("mutation,kcat\nA2G,5\nG2A,5\nA99G,1\nA2G,fast\n")
    message = str(e.value)
    assert "3 of 4 rows" in message
    assert "line 3: G2A expects G at position 2, but the parent has A" in message
    assert "line 4" in message and "line 5" in message
    assert "experiments" not in project.manifest()
    assert not (project.path / "library").exists()


@pytest.mark.parametrize("text", [
    "mutation,sequence,kcat\nA2G,MAEGNTLISV,1\n",        # they disagree
    f"name,sequence,kcat\nx,{TARGET},1\nx,{ORTHOLOG},2\n",  # one name, two sequences
    "mutation,parent,kcat\nA2G,nobody,1\n",
    "pos,sub,kcat\n0,G,1\n",
    "pos,sub,kcat\n3,A2G,1\n",
    "mutation,kcat\n,1\n",
    "enzyme,kcat\nfoo,1\n",
    "mutation,Vmax\nA2G,1\n",
])
def test_rejected(load, text):
    with pytest.raises(BeakProjectError):
        load(text)


def test_reimport_replaces_and_drops_unused_sequences(project, load):
    load("mutation,kcat\nL7F,1\n", name="keep")
    load("name,mutation,kcat\nm1,A2G,5\n")
    summary = load("name,mutation,kcat\nm1,A2L,5\n")    # corrected file, same name
    assert summary["replaced"]
    assert set(by_sequence(project)["mutations"]) == {"", "A2L", "L7F"}
    assert len(project.manifest()["experiments"]) == 2


def test_dry_run_writes_nothing(project, load):
    assert load("mutation,kcat\nA2G,5\n", dry_run=True)["n_measurements"] == 1
    assert project.library().empty and project.measurements().empty


def test_failed_download_is_reported(load):
    def offline(accession):
        raise OSError("no network")
    with pytest.raises(BeakProjectError, match="couldn't download P12345"):
        load("uniprot,kcat\nP12345,1\n", fetch=offline)


# ---- interfaces ----

def test_cli(project, tmp_path):
    csv = tmp_path / "round 1.csv"
    csv.write_text("variant,kcat\nA2G,5\n")
    args = ["project", "import", "demo", str(csv), "--values", "kcat"]
    result = CliRunner().invoke(main, args + ["--unit", "kcat=1/s", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["experiment"] == "round_1"
    assert "Replaced" in CliRunner().invoke(main, args).output
    assert CliRunner().invoke(main, args + ["--column", "colour=x"]).exit_code == 2
    assert CliRunner().invoke(main, args + ["--offset", "5"]).exit_code == 1


@pytest.mark.parametrize("text,imported", [
    ("mutation,kcat,kcat_sd,replicate\nA2G,5,0.1,1\n", True),
    ("mutation,kcat\nG2A,5\n", False),
])
def test_dialog(project, tmp_path, text, imported):
    from textual.app import App
    from textual.widgets import Input, Label
    from beak.tui.screens.import_experiment import ImportExperimentModal

    csv = tmp_path / "d.csv"
    csv.write_text(text)
    results = []

    async def drive():
        app = App()
        async with app.run_test(size=(120, 60)) as pilot:
            modal = ImportExperimentModal(project)
            app.push_screen(modal, results.append)
            await pilot.pause()
            modal.query_one("#csv-path", Input).value = str(csv)
            modal.query_one("#exp-name", Input).value = "exp"
            modal._do_preview()
            await pilot.pause()
            assert modal.query_one("#prop-cols", Input).value == "kcat"
            modal._do_import()
            await app.workers.wait_for_complete()
            await pilot.pause()
            if not imported:
                status = modal.query_one("#status-line", Label)
                assert "expects G at position 2" in str(status.render())
    asyncio.run(drive())
    assert results == (["exp"] if imported else [])
    assert bool(project.manifest().get("experiments")) == imported
