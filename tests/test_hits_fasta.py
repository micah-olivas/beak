"""The FASTA file of a search's hits holds the hits and nothing else.

A fake `mmseqs` writes what the real one does: before each query's hits, a
title line with no sequence. The title is the name of an unrelated database
entry, and can be the name of a real hit.
"""

import os
import subprocess
from types import SimpleNamespace

import pytest

from beak.remote.pipeline import Pipeline, PipelineStep
from beak.remote.pipeline_scripts import generate_search_commands
from beak.remote.search import MMseqsSearch
from beak.tui.widgets.layers_panel import LayersPanel

ONE_QUERY = ">other \n>hitA desc a\nMKTA\n>hitB desc b\nMKTC\n"
TWO_QUERIES = ONE_QUERY + ">hitA desc a \n>hitC desc c\nMWWW\n"
SECOND_HAS_NONE = ONE_QUERY + ">hitA desc a \n"
NO_HITS = ">other \n"

CASES = [
    (ONE_QUERY, ">hitA desc a\nMKTA\n>hitB desc b\nMKTC\n"),
    (TWO_QUERIES, ">hitA desc a\nMKTA\n>hitB desc b\nMKTC\n>hitC desc c\nMWWW\n"),
    (SECOND_HAS_NONE, ">hitA desc a\nMKTA\n>hitB desc b\nMKTC\n"),
    (NO_HITS, ""),
]


@pytest.fixture
def shell(tmp_path):
    fake = tmp_path / "bin" / "mmseqs"
    fake.parent.mkdir()
    fake.write_text('#!/bin/bash\n[ "$1" != result2flat ] || '
                    '{ [ -z "$FAIL" ] || exit 1; printf "%s" "$FLAT" > "$5"; }\n')
    fake.chmod(0o755)

    def run(script, flat, fail=""):
        env = dict(os.environ, FLAT=flat, FAIL=fail,
                   PATH=f"{fake.parent}:{os.environ['PATH']}")
        return subprocess.run(["bash", "-c", script], env=env,
                              capture_output=True, text=True)
    return run


def _search(tmp_path, shell, flat, fail=""):
    m = MMseqsSearch.__new__(MMseqsSearch)
    m.status = lambda job_id: {"status": "COMPLETED"}
    m._load_job_db = lambda: {"j": {"remote_path": str(tmp_path),
                                    "database_path": "/db"}}

    def run(command, **kwargs):
        done = shell(command, flat, fail)
        return SimpleNamespace(stdout=done.stdout, stderr=done.stderr,
                               ok=done.returncode == 0)
    m.conn = SimpleNamespace(run=run)
    return m


@pytest.mark.parametrize("flat,expected", CASES)
def test_search_keeps_only_hits(tmp_path, shell, flat, expected):
    path = _search(tmp_path, shell, flat).ensure_remote_hits_fasta("j")
    assert open(path).read() == expected
    assert sorted(p.name for p in tmp_path.iterdir()) == ["bin", "hits.fasta"]


def test_failed_build_leaves_no_file_to_reuse(tmp_path, shell):
    with pytest.raises(RuntimeError, match="Failed to build"):
        _search(tmp_path, shell, ONE_QUERY, fail="1").ensure_remote_hits_fasta("j")
    assert not (tmp_path / "hits.fasta").exists()


@pytest.mark.parametrize("flat,expected", CASES)
def test_pipeline_keeps_only_hits_and_counts_them(tmp_path, shell, flat, expected):
    step = PipelineStep(step_type="search", step_name="s",
                        params={"database": "/db"})
    commands = "\n".join(generate_search_commands(
        step, str(tmp_path), "in.fasta", "out", str(tmp_path), "/dbs"))
    n = expected.count(">")

    def condition(kind, value):
        check = PipelineStep(step_type="align", step_name="a", params={},
                             condition=lambda context: True,
                             condition_spec={"type": kind, "value": value})
        line = Pipeline.__new__(Pipeline)._condition_to_bash_guard(check)
        return f"{line} echo {kind}_{value}; fi"

    # macOS bash has no associative arrays; one entry doesn't need them.
    done = shell("set -e\nCONTEXT=()\n" + commands + "\n" + "\n".join([
        condition("min_hits", n), condition("min_hits", n + 1),
        condition("max_hits", n)]), flat)
    assert done.returncode == 0, done.stderr
    assert (tmp_path / "out.fasta").read_text() == expected
    assert done.stdout.splitlines() == [
        f"Found {n} hits", f"min_hits_{n}", f"max_hits_{n}"]


def _pull(tmp_path, fasta):
    """Pull a finished search into a project; return what it changed."""
    source = tmp_path / "hits.fasta"
    source.write_text(fasta)
    seen = SimpleNamespace(fields={}, notes=[], cleaned=[], taxonomy=0)
    project = SimpleNamespace(
        active_homologs_dir=lambda ensure=False: tmp_path,
        active_set=lambda: {"remote": {"search_job_id": "j",
                                       "search_database": "swissprot"}},
        update_active_set=lambda **fields: seen.fields.update(fields))

    def build_taxonomy():
        seen.taxonomy += 1
    panel = SimpleNamespace(
        _pulling_kinds=set(), _project=project, _cleanup_warn=print,
        _build_taxonomy=build_taxonomy,
        notify=lambda text, **kwargs: seen.notes.append(text),
        app=SimpleNamespace(call_from_thread=lambda f, *a, **k: f(*a, **k)))
    mgr = SimpleNamespace(
        get_results=lambda *a, **k: {"fasta": source},
        cleanup=lambda job_id, **k: seen.cleaned.append(job_id))
    LayersPanel._pull_homologs_now(panel, mgr, "j")
    assert panel._pulling_kinds == set()
    return seen


def test_app_does_not_wait_forever_on_a_search_with_no_hits(tmp_path):
    seen = _pull(tmp_path, "")
    # A set with a search job and no homologs is shown as still searching.
    assert seen.fields == {"remote": {"search_database": "swissprot"}}
    assert "no homologs" in seen.notes[-1]
    assert seen.cleaned == ["j"]
    assert seen.taxonomy == 0
    assert not (tmp_path / "sequences.fasta").exists()


def test_app_records_the_number_of_hits(tmp_path):
    seen = _pull(tmp_path, ">a\nMK\n>b\nMK\n")
    assert seen.fields["n_homologs"] == 2
    assert seen.cleaned == ["j"]
    assert seen.taxonomy == 1
    assert (tmp_path / "sequences.fasta").read_text() == ">a\nMK\n>b\nMK\n"
