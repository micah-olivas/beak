"""Job scripts must record FAILED when a tool fails, not COMPLETED.

The search script pipes `mmseqs search` through `tee`. Without `pipefail`
a failed search (for example against a plain FASTA, which MMseqs2 rejects
with "needs header information") exited 0 through tee and the job was
marked COMPLETED with no results. These tests run the real generated
script locally against a fake `mmseqs`.
"""

import os
import stat
import subprocess

import pytest

from beak.remote.align import _CMD_BUILDERS, build_align_script
from beak.remote.base import job_script_preamble
from beak.remote.search import build_search_script
from beak.remote.taxonomy import build_taxonomy_script

FAKE_MMSEQS = """#!/bin/bash
case "$1" in
  createdb) touch "$3" ;;
  search)
    if [ -n "$FAIL_SEARCH" ]; then
      echo "Database $3 needs header information" >&2; exit 1
    fi
    touch "$4" ;;
  convertalis)
    if [[ "$*" == *taxlineage* ]] && [ -n "$FAIL_TAX" ]; then exit 1; fi
    touch "$5" ;;
esac
"""


def _status(job_dir):
    return (job_dir / "status.txt").read_text().split()


@pytest.fixture
def run_search(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "mmseqs"
    fake.write_text(FAKE_MMSEQS)
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    job = tmp_path / "job"
    (job / "tmp").mkdir(parents=True)
    (job / "query.fasta").write_text(">q\nMAEGNTL\n")
    script = tmp_path / "run.sh"
    script.write_text(build_search_script(
        str(job), str(job / "query.fasta"), str(tmp_path / "db"), "-s 7.5"))

    def run(**env):
        e = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}", **env)
        proc = subprocess.run(["bash", str(script)], env=e,
                              capture_output=True, text=True)
        return proc, job
    return run


def test_successful_search_is_completed(run_search):
    proc, job = run_search()
    assert proc.returncode == 0
    assert _status(job)[-1] == "COMPLETED"
    assert (job / "results.m8").exists()


def test_failed_search_is_failed_not_completed(run_search):
    proc, job = run_search(FAIL_SEARCH="1")
    status = _status(job)
    assert status[-1] == "FAILED"
    assert "COMPLETED" not in status
    assert proc.returncode != 0
    assert not (job / "results.m8").exists()
    assert not (job / "tmp").exists()


def test_missing_taxonomy_is_still_completed(run_search):
    # Hit taxonomy is best-effort; a DB without it must not fail the job.
    proc, job = run_search(FAIL_TAX="1")
    assert _status(job)[-1] == "COMPLETED"


def test_preamble_catches_failure_inside_tee(tmp_path):
    job = tmp_path / "job"
    job.mkdir()
    script = tmp_path / "s.sh"
    script.write_text(
        "#!/bin/bash\n" + job_script_preamble(str(job))
        + f"echo RUNNING > {job}/status.txt\n"
        + f"false 2>&1 | tee {job}/log\n"
        + f"echo COMPLETED >> {job}/status.txt\n")
    subprocess.run(["bash", str(script)], capture_output=True)
    assert _status(job)[-1] == "FAILED"
    assert "COMPLETED" not in _status(job)


def _run_with_fake(tmp_path, tool, fake_body, script_text, **env):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / tool
    fake.write_text(fake_body)
    fake.chmod(0o755)
    script = tmp_path / "run.sh"
    script.write_text(script_text)
    e = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}", **env)
    subprocess.run(["bash", str(script)], env=e, capture_output=True)


FAKE_TAXONOMY = """#!/bin/bash
case "$1" in
  createdb) touch "$3" ;;
  taxonomy) touch "$4"; [ -z "$FAIL" ] ;;
  createtsv) touch "$4" ;;
esac
"""


@pytest.mark.parametrize("fail,expected", [("", "COMPLETED"), ("1", "FAILED")])
def test_taxonomy_status_and_cleanup(tmp_path, fail, expected):
    job = tmp_path / "job"
    (job / "tmp").mkdir(parents=True)
    (job / "query.fasta").write_text(">q\nMAEGNTL\n")
    _run_with_fake(tmp_path, "mmseqs", FAKE_TAXONOMY, build_taxonomy_script(
        str(job), str(job / "query.fasta"), str(tmp_path / "db"), ""), FAIL=fail)
    assert {"COMPLETED", "FAILED"} & set(_status(job)) == {expected}
    assert (job / "results.tsv").exists() == (not fail)
    # Scratch is deleted whether or not the job succeeded.
    left = {p.name for p in job.iterdir()}
    assert not left & {"tmp", "queryDB", "taxonomyResult"}


FAKE_CLUSTALO = """#!/bin/bash
[ -n "$FAIL" ] && exit 1
while [ $# -gt 0 ]; do
  [ "$1" = "-o" ] && echo ">q" > "$2"
  shift
done
exit 0
"""


@pytest.mark.parametrize("fail,expected", [("", "COMPLETED"), ("1", "FAILED")])
def test_align_status(tmp_path, fail, expected):
    job = tmp_path / "job"
    job.mkdir()
    (job / "input.fasta").write_text(">q\nMAEGNTL\n")
    filtered, out, log = (str(job / n) for n in (
        "filtered_input.fasta", "alignment.fasta", "clustalo.log"))
    cmd = _CMD_BUILDERS["clustalo"](filtered, out, "fasta", log, {})
    _run_with_fake(tmp_path, "clustalo", FAKE_CLUSTALO, build_align_script(
        str(job), str(job / "input.fasta"), filtered, out, log,
        "Clustal Omega", cmd), FAIL=fail)
    assert {"COMPLETED", "FAILED"} & set(_status(job)) == {expected}
