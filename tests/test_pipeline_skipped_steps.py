"""A step can be skipped, and the steps after it have to cope.

The generated script runs in a real shell with fake tools. The fake search
finds three hits, 5, 10 and 20 residues long, and the other tools copy their
input to their output, so the outputs show which file each step read.
"""

import os
import subprocess
from types import SimpleNamespace

import pytest

from beak.remote.pipeline import Pipeline

TOOLS = {
    "mmseqs": """
case "$1" in
  createdb) cp "$2" "$3" ;;
  result2flat) printf ">h5\\nMMMMM\\n>h10\\nMMMMMMMMMM\\n>h20\\nMMMMMMMMMMMMMMMMMMMM\\n" > "$5" ;;
  createtsv) cp "$2" "$4" ;;
esac""",
    "clustalo": """
while [ $# -gt 0 ]; do
  case "$1" in -i) input=$2 ;; -o) output=$2 ;; esac; shift
done
cp "$input" "$output" """,
    "iqtree2": """cp "$2" "$4.treefile" """,
    "docker": """
while [ $# -gt 0 ]; do
  case "$1" in --input) input=$2 ;; --output) output=$2 ;; esac; shift
done
[ -z "$input" ] || cp "$input" "$output/mean_embeddings.pkl" """,
    # Not installed as far as the script can tell, so it falls back to awk.
    "seqkit": "exit 1",
}
YES, NO = 3, 4  # if_min_hits(3) runs a step after three hits, (4) skips it


@pytest.fixture
def run(tmp_path):
    tools = tmp_path / "bin"
    tools.mkdir()
    for name, body in TOOLS.items():
        if name != "seqkit":
            (tools / name).write_text(f"#!/bin/bash\n{body}\n")
            (tools / name).chmod(0o755)
    job = tmp_path / "job"
    job.mkdir()
    (job / "input.fasta").write_text(">q\nMAEG\n")
    env = dict(os.environ, PATH=f"{tools}:/usr/bin:/bin")

    def shell(script):
        return subprocess.run(["bash", "-c", script], env=env,
                              capture_output=True, text=True)

    def go(*steps):
        """Run search plus `steps`: (type, min hits or None, params)."""
        p = Pipeline.__new__(Pipeline)
        p.steps, p.initial_input = [], None
        p.DB_BASE_PATH, p.remote_job_dir = str(tmp_path), str(tmp_path)
        p._resolve_docker_dir = lambda: (str(tmp_path), "beak", True)
        p.search("query.fasta", database="swissprot")
        for kind, min_hits, params in steps:
            if min_hits is None:
                getattr(p, kind)(**params)
            else:
                p.if_min_hits(min_hits).then(kind, **params)
        # macOS bash has no associative arrays; one entry doesn't need them.
        done = shell(p._generate_pipeline_script("j", str(job)).replace(
            "declare -A CONTEXT", "CONTEXT=()"))
        status = (job / "status.txt").read_text().split()[-1]
        assert status == "COMPLETED", done.stdout + done.stderr

        p._load_job_db = lambda: {"j": {
            "name": "n", "remote_path": str(job),
            "steps": [{"type": s.step_type, "params": s.params} for s in p.steps]}}
        p.status = lambda job_id: {"status": "COMPLETED", "runtime": "1"}
        p.conn = SimpleNamespace(run=lambda c, **k: shell(c))
        stages = [s["label"] for s in p.detailed_status("j")["stages"]]
        assert all(s["status"] in ("COMPLETED", "SKIPPED")
                   for s in p.detailed_status("j")["steps"])
        return SimpleNamespace(stages=stages, log=done.stdout, read=lambda path: [
            line[1:] for line in (job / path).read_text().splitlines()
            if line.startswith(">")], has=lambda path: (job / path).exists())
    return go


ALL, LONG = ["h5", "h10", "h20"], ["h10", "h20"]
FILTER = {"size": (8, 100)}


@pytest.mark.parametrize("min_hits,expected", [(YES, LONG), (NO, ALL)])
@pytest.mark.parametrize("step,output", [
    ("align", "alignment.fasta"), ("taxonomy", "taxonomy.tsv"),
    ("embeddings", "embeddings/mean_embeddings.pkl"),
    ("filter", "filtered.fasta")])
def test_step_after_a_conditional_filter(run, min_hits, expected, step, output):
    done = run(("filter", min_hits, FILTER), (step, None, {}))
    assert done.read(f"03_{step}/{output}") == expected
    assert done.has("02_filter") == (min_hits == YES)
    assert done.stages == [
        "Step 1: search",
        "Step 2: filter" + ("" if min_hits == YES else " (skipped)"),
        f"Step 3: {step}"]


def test_several_skipped_steps_in_a_row(run):
    done = run(("filter", None, FILTER), ("filter", NO, {"size": (15, 100)}),
               ("filter", NO, {"size": (1, 2)}), ("align", None, {}))
    assert done.read("05_align/alignment.fasta") == LONG


def test_tree_is_skipped_with_its_alignment(run):
    done = run(("align", NO, {}), ("tree", None, {}),
               ("embeddings", None, {}))
    assert "Skipping step 3 (tree)" in done.log
    assert done.stages[1:] == ["Step 2: align (skipped)",
                               "Step 3: tree (skipped)", "Step 4: embeddings"]
    assert done.read("04_embeddings/embeddings/mean_embeddings.pkl") == ALL


def test_tree_uses_an_earlier_alignment_that_did_run(run):
    done = run(("align", None, {}), ("align", NO, {"algorithm": "mafft"}),
               ("tree", None, {}))
    assert done.read("04_tree/tree.nwk") == ALL


def test_tree_after_embeddings_reads_the_alignment(run):
    done = run(("filter", None, FILTER), ("align", None, {}),
               ("embeddings", None, {}), ("tree", None, {}))
    assert done.read("05_tree/tree.nwk") == LONG


def test_tree_reads_the_format_the_alignment_was_written_in(run):
    done = run(("align", None, {"output_format": "phylip"}), ("tree", None, {}))
    assert done.has("02_align/alignment.phylip")
    assert done.read("03_tree/tree.nwk") == ALL


def test_second_search_starts_from_the_hits_of_the_first(run):
    p = Pipeline.__new__(Pipeline)
    p.steps, p.initial_input = [], None
    p.DB_BASE_PATH = "/dbs"
    p.search("query.fasta", database="swissprot")
    p.steps.append(p.steps[0])
    script = p._generate_pipeline_script("j", "/job")
    assert script.count("mmseqs createdb $SEQUENCES ") == 2
    assert "/job//job" not in script
