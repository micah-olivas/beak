"""Tests for `beak project history`.

Covers the rendering contract rather than the storage contract (that
is `test_project_history.py`): the compact table must stay legible on
a narrow terminal, filters must compose, and `--json` must round-trip
through `json.dumps` despite TOML handing back real datetimes.
"""

import json
import re

import pytest
from click.testing import CliRunner

from beak.cli import main
from beak.project.history import record_run

_ANSI = re.compile(r'\x1b\[[0-9;]*m')


def plain(result) -> str:
    """Rendered output with Rich's colour codes stripped.

    Rich highlights numbers and paths inline, so a raw substring test
    for "4 run(s)" fails on styling alone.
    """
    return _ANSI.sub('', result.output)


@pytest.fixture
def runner():
    return CliRunner()


@pytest.fixture(autouse=True)
def wide_console(monkeypatch):
    """Rich reads COLUMNS; click's terminal_width doesn't reach it."""
    monkeypatch.setenv('COLUMNS', '140')


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A project directory with a handful of recorded runs."""
    import beak.project.project as project_mod

    projects_dir = tmp_path / "projects"
    proj_path = projects_dir / "Demo"
    proj_path.mkdir(parents=True)
    (proj_path / "beak.project.toml").write_text(
        '[project]\nname = "Demo"\n'
    )
    monkeypatch.setattr(project_mod, "PROJECTS_DIR", projects_dir)

    record_run(proj_path, "project.init", tool="beak",
               params={"source": "file", "length": 546})
    record_run(proj_path, "homologs.search", tool="mmseqs",
               tool_version="15-6f452", set_name="Extensive",
               job_id="a9fb17ad", host="shr-zion",
               database={"name": "uniprotkb",
                         "path": "/srv/protein_sequence_databases/UniProtKB"},
               params={"preset": "exhaustive", "s": 8.5, "max_seqs": 100000},
               invocation="beak search target.fasta --db uniprotkb "
                          "--preset exhaustive",
               commands=[
                   "mmseqs createdb /j/query.fasta /j/queryDB --dbtype 1",
                   "mmseqs search /j/queryDB /srv/db/UniProtKB /j/resultDB "
                   "/j/tmp -s 8.5 -e 10 --max-seqs 100000",
               ],
               outputs=[{"path": "homologs/sets/Extensive/sequences.fasta",
                         "n_records": 7013, "sha256": "a" * 64}])
    record_run(proj_path, "homologs.align", tool="clustalo",
               set_name="Extensive")
    record_run(proj_path, "homologs.filter", tool="beak", set_name="Other",
               params={"min_length": 120})
    return proj_path


def test_lists_every_run_by_default(runner, project):
    result = runner.invoke(main, ['project', 'history', 'Demo'])
    assert result.exit_code == 0
    output = plain(result)
    for action in ('project.init', 'homologs.search',
                   'homologs.align', 'homologs.filter'):
        assert action in output
    assert '4 run(s)' in output


def test_action_filter_is_exact_unless_dotted(runner, project):
    exact = plain(runner.invoke(main, ['project', 'history', 'Demo',
                                       '--action', 'homologs.search']))
    assert 'homologs.search' in exact
    assert 'homologs.align' not in exact

    prefix = plain(runner.invoke(main, ['project', 'history', 'Demo',
                                        '--action', 'homologs.']))
    assert 'homologs.search' in prefix
    assert 'homologs.align' in prefix
    assert 'project.init' not in prefix


def test_set_filter_and_limit_compose(runner, project):
    result = plain(runner.invoke(main, ['project', 'history', 'Demo',
                                        '--set', 'Extensive']))
    assert 'homologs.search' in result
    assert 'homologs.filter' not in result
    assert '2 run(s)' in result

    last = plain(runner.invoke(main, ['project', 'history', 'Demo', '-n', '1']))
    assert 'homologs.filter' in last
    assert 'homologs.search' not in last


def test_full_shows_every_parameter(runner, project):
    result = runner.invoke(main, ['project', 'history', 'Demo',
                                  '--action', 'homologs.search', '--full'])
    assert result.exit_code == 0
    output = plain(result)
    # The compact view truncates these; --full is the complete record.
    assert 'exhaustive' in output
    assert '100000' in output
    assert '/srv/protein_sequence_databases/UniProtKB' in output
    assert 'a9fb17ad' in output
    assert 'shr-zion' in output
    assert '7,013 records' in output


def test_json_output_survives_datetime_fields(runner, project):
    """TOML hands back datetimes; naive json.dumps would raise."""
    result = runner.invoke(main, ['project', 'history', 'Demo',
                                  '--action', 'homologs.search', '--json'])
    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert len(payload) == 1
    run = payload[0]
    assert run['job_id'] == 'a9fb17ad'
    assert run['params']['s'] == 8.5
    assert isinstance(run['finished_at'], str)


def test_narrow_terminal_keeps_actions_readable(runner, project, monkeypatch):
    """At 80 columns the tool column is dropped, not the action.

    Rich would otherwise shave every column proportionally and render
    "homologs.s…" for three different actions.
    """
    monkeypatch.setenv('COLUMNS', '80')
    result = runner.invoke(main, ['project', 'history', 'Demo'])
    assert result.exit_code == 0
    output = plain(result)
    assert 'homologs.search' in output
    assert 'homologs.align' in output
    assert 'mmseqs' not in output
    for line in output.splitlines():
        assert len(line) <= 80


def test_wide_terminal_shows_the_tool(runner, project):
    output = plain(runner.invoke(main, ['project', 'history', 'Demo']))
    assert 'mmseqs 15-6f452' in output
    assert 'clustalo' in output


def test_full_shows_commands_and_invocation(runner, project):
    """The command is the ground truth for what ran; show it verbatim."""
    result = runner.invoke(main, ['project', 'history', 'Demo',
                                  '--action', 'homologs.search', '--full'])
    output = plain(result)
    assert 'invoked as' in output
    assert 'beak search target.fasta --db uniprotkb' in output
    assert 'commands' in output
    assert 'mmseqs search /j/queryDB /srv/db/UniProtKB' in output
    assert '--max-seqs 100000' in output


def test_full_shows_output_hashes(runner, project):
    result = runner.invoke(main, ['project', 'history', 'Demo',
                                  '--action', 'homologs.search', '--full'])
    output = plain(result)
    assert 'sha256' in output
    assert 'a' * 64 in output


def test_check_passes_when_a_file_still_matches(runner, project):
    import hashlib
    from beak.project.history import record_run as rec

    fasta = project / "hits.fasta"
    fasta.write_bytes(b">a\nMKV\n")
    digest = hashlib.sha256(b">a\nMKV\n").hexdigest()
    rec(project, "homologs.search",
        outputs=[{"path": "hits.fasta", "sha256": digest}])

    result = runner.invoke(main, ['project', 'history', 'Demo',
                                  '--action', 'homologs.search', '--check'])
    output = plain(result)
    assert 'ok' in output
    assert 'No output contradicts its recorded hash' in output


def test_check_fails_with_exit_code_when_a_file_changed(runner, project):
    """A changed output is the one state a script should branch on."""
    import hashlib
    from beak.project.history import record_run as rec

    fasta = project / "hits.fasta"
    fasta.write_bytes(b">a\nMKV\n")
    stale = hashlib.sha256(b">a\nSOMETHINGELSE\n").hexdigest()
    rec(project, "homologs.filter",
        outputs=[{"path": "hits.fasta", "sha256": stale}])

    result = runner.invoke(main, ['project', 'history', 'Demo',
                                  '--action', 'homologs.filter', '--check'])
    assert result.exit_code == 1
    output = plain(result)
    assert 'changed' in output
    assert 'no longer match' in output


def test_check_json_is_machine_readable(runner, project):
    import hashlib
    from beak.project.history import record_run as rec

    fasta = project / "hits.fasta"
    fasta.write_bytes(b">a\nMKV\n")
    rec(project, "homologs.search", outputs=[{
        "path": "hits.fasta",
        "sha256": hashlib.sha256(b">a\nMKV\n").hexdigest(),
    }])

    result = runner.invoke(main, ['project', 'history', 'Demo',
                                  '--action', 'homologs.search',
                                  '--check', '--json'])
    payload = json.loads(result.output)
    statuses = {row['path']: row['status'] for row in payload}
    assert statuses['hits.fasta'] == 'ok'


def test_check_does_not_flag_a_path_a_later_run_rewrote(runner, project):
    """Filtering a set must not make the search look like corruption."""
    import hashlib
    from beak.project.history import record_run as rec

    fasta = project / "sequences.fasta"
    fasta.write_bytes(b">a\nMKV\n>b\nM\n")
    rec(project, "homologs.search", outputs=[{
        "path": "sequences.fasta",
        "sha256": hashlib.sha256(b">a\nMKV\n>b\nM\n").hexdigest(),
    }])
    fasta.write_bytes(b">a\nMKV\n")
    rec(project, "homologs.filter", outputs=[{
        "path": "sequences.fasta",
        "sha256": hashlib.sha256(b">a\nMKV\n").hexdigest(),
    }])

    result = runner.invoke(main, ['project', 'history', 'Demo', '--check'])
    assert result.exit_code == 0
    output = plain(result)
    assert 'superseded' in output
    assert 'changed' not in output


def test_no_history_says_so_without_erroring(runner, tmp_path, monkeypatch):
    """A project predating history tracking must not look broken."""
    import beak.project.project as project_mod

    projects_dir = tmp_path / "projects"
    proj_path = projects_dir / "Old"
    proj_path.mkdir(parents=True)
    (proj_path / "beak.project.toml").write_text('[project]\nname = "Old"\n')
    monkeypatch.setattr(project_mod, "PROJECTS_DIR", projects_dir)

    result = runner.invoke(main, ['project', 'history', 'Old'])
    assert result.exit_code == 0
    output = plain(result)
    assert 'No runs recorded' in output
    assert 'predates history tracking' in output


def test_unknown_project_is_a_clean_error(runner, tmp_path, monkeypatch):
    import beak.project.project as project_mod
    monkeypatch.setattr(project_mod, "PROJECTS_DIR", tmp_path / "projects")
    result = runner.invoke(main, ['project', 'history', 'Nope'])
    assert result.exit_code != 0
    assert "not found" in plain(result)
