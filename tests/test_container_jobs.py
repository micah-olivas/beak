"""Embeddings jobs run in a container as root.

Their files have to be handed over to the user, and stopping or deleting a
job has to reach into the container. A local shell stands in for the server
and a fake `docker` records what it is asked to do.
"""

import os
import subprocess
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from beak.remote.base import RemoteJobManager
from beak.remote.embeddings import ESMEmbeddings
from beak.remote.pipeline import Pipeline

FAKE_DOCKER = """#!/bin/bash
echo "$*" >> "$DOCKER_LOG"
case "$*" in *generate_embeddings*) [ -z "$FAIL" ] || exit 3 ;; esac
"""

EMBEDDINGS = {"job_type": "embeddings"}
PIPELINE = {"job_type": "pipeline",
            "steps": [{"type": "search"}, {"type": "embeddings"}]}
SEARCH = {"job_type": "search"}
SEARCH_PIPELINE = {"job_type": "pipeline", "steps": [{"type": "search"}]}


@pytest.fixture
def lab(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "docker.log"
    log.write_text("")
    (bin_dir / "docker").write_text(FAKE_DOCKER)
    # A local test can't create files owned by root, so `find` claims to.
    (bin_dir / "find").write_text('#!/bin/bash\n[ -z "$ROOT_FILES" ] || echo "$1/x"\n')
    for tool in bin_dir.iterdir():
        tool.chmod(0o755)
    env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}",
               DOCKER_LOG=str(log))
    job = tmp_path / "jobs" / "j"
    (job / "embeddings").mkdir(parents=True)

    def shell(script, **extra):
        return subprocess.run(["bash", "-c", script], env={**env, **extra},
                              capture_output=True, text=True)

    def manager(record, **extra):
        m = RemoteJobManager.__new__(RemoteJobManager)
        m.remote_job_dir = str(tmp_path / "jobs")
        m.db = {"j": {"name": "n", "pid": "99999999", "remote_path": str(job),
                      **record}}
        m._load_job_db = lambda: m.db

        @contextmanager
        def mutate():
            yield m.db
        m._mutate_job_db = mutate
        m._resolve_docker_dir = lambda: (str(tmp_path), "beak", True)

        def run(command, **kwargs):
            done = shell(command, **extra)
            return SimpleNamespace(stdout=done.stdout, stderr=done.stderr,
                                   ok=done.returncode == 0,
                                   return_code=done.returncode)
        m.conn = SimpleNamespace(run=run)
        return m

    return SimpleNamespace(shell=shell, manager=manager, job=job, tmp=tmp_path,
                           docker=lambda: log.read_text().splitlines())


OWNER = f"{os.getuid()}:{os.getgid()}"


@pytest.mark.parametrize("fail", ["", "1"])
def test_embeddings_job_hands_over_its_files(lab, fail):
    m = ESMEmbeddings.__new__(ESMEmbeddings)
    m._resolve_docker_dir = lambda: (str(lab.tmp), "beak", True)
    lab.shell(m._generate_job_script(
        str(lab.job), "in.fasta", "esm2_t6_8M_UR50D", [-1], True, False, 0),
        FAIL=fail)
    assert lab.docker()[-1].endswith(f"chown -hR {OWNER} {lab.job}/embeddings")
    status = (lab.job / "status.txt").read_text().split()
    assert status[-1] == ("FAILED" if fail else "COMPLETED")


@pytest.mark.parametrize("fail", ["", "1"])
def test_pipeline_step_hands_over_its_files(lab, fail):
    m = Pipeline.__new__(Pipeline)
    m.steps, m.initial_input = [], "in.fasta"
    m.remote_job_dir = str(lab.tmp / "jobs")
    m._resolve_docker_dir = lambda: (str(lab.tmp), "beak", True)
    m.embeddings(model="esm2_t6_8M_UR50D")
    # macOS bash has no associative arrays; this step doesn't use one.
    lab.shell(m._generate_pipeline_script("j", str(lab.job)).replace(
        "declare -A CONTEXT", "CONTEXT=()"), FAIL=fail)
    assert lab.docker()[-1].endswith(
        f"chown -hR {OWNER} {lab.job}/01_embeddings/embeddings")
    status = (lab.job / "status.txt").read_text().split()
    assert status[-1] == ("FAILED" if fail else "COMPLETED")


@pytest.mark.parametrize("record", [EMBEDDINGS, PIPELINE])
def test_cancel_stops_the_process_in_the_container(lab, record):
    lab.manager(record).cancel("j")
    call, = lab.docker()
    assert call.endswith(f"exec -T embeddings pkill -TERM -f -- {lab.job}/")


@pytest.mark.parametrize("record", [EMBEDDINGS, PIPELINE])
def test_delete_takes_over_root_files_first(lab, record):
    m = lab.manager(record, ROOT_FILES="1")
    m.cleanup("j")
    call, = lab.docker()
    assert call.endswith(f"exec -T embeddings chown -hR {OWNER} {lab.job}")
    assert not lab.job.exists()
    assert m.db == {}


def test_delete_leaves_the_container_alone_if_files_are_yours(lab):
    lab.manager(EMBEDDINGS).cleanup("j")
    assert lab.docker() == []
    assert not lab.job.exists()


@pytest.mark.parametrize("record", [SEARCH, SEARCH_PIPELINE])
def test_other_jobs_never_touch_the_container(lab, record):
    m = lab.manager(record, ROOT_FILES="1")
    m.cancel("j")
    m.cleanup("j")
    assert lab.docker() == []
    assert not lab.job.exists()


def test_delete_does_not_follow_a_linked_folder(lab):
    # chown runs as root, so it must not run on a link to somewhere else.
    real = lab.tmp / "elsewhere"
    real.mkdir()
    (real / "keep").touch()
    (lab.job / "embeddings").rmdir()
    lab.job.rmdir()
    lab.job.symlink_to(real)
    lab.manager(EMBEDDINGS, ROOT_FILES="1").cleanup("j")
    assert lab.docker() == []
    assert (real / "keep").exists()
