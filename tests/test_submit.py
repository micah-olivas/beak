"""Submitting a job when the connection drops.

Jobs are submitted for real, with a local shell standing in for the server,
so these tests cover the start command itself: whatever happens to the
connection, a job that runs has a record and runs only once.
"""

import json
import os
import shutil
import subprocess
import threading
import time
from types import SimpleNamespace

import pytest

from beak.remote import base
from beak.remote.align import Align
from beak.remote.base import RemoteJobManager
from beak.remote.embeddings import ESMEmbeddings
from beak.remote.pipeline import Pipeline
from beak.remote.search import MMseqsSearch
from beak.remote.taxonomy import MMseqsTaxonomy

JOB_TYPES = ["search", "taxonomy", "align", "embeddings", "pipeline"]
DROP = OSError(49, "Can't assign requested address")


class LocalServer:
    """Runs commands in a local shell, dropping the connection on request.

    `before` and `after` map a piece of a command to how many times the
    connection should drop before the command runs, or after it has run.
    """

    host = "local"

    def __init__(self, env):
        self.env = env
        self.before, self.after = {}, {}
        self.put_errors = []
        self.closes = 0

    def _drops(self, plan, command):
        for text, times in plan.items():
            if text in command and times:
                plan[text] -= 1
                return True
        return False

    def run(self, command, **kwargs):
        if self._drops(self.before, command):
            raise DROP
        done = subprocess.run(["bash", "-c", command], env=self.env,
                              capture_output=True, text=True)
        if self._drops(self.after, command):
            return SimpleNamespace(stdout="", stderr="", ok=False, exited=-1)
        return SimpleNamespace(stdout=done.stdout, stderr=done.stderr,
                               ok=done.returncode == 0, exited=done.returncode)

    def put(self, local, remote):
        if self.put_errors:
            raise self.put_errors.pop(0)
        shutil.copy(local, remote)

    def open(self):
        pass

    def close(self):
        self.closes += 1


@pytest.fixture(scope="module")
def tools(tmp_path_factory):
    """Stand-in programs. `nohup` also counts how often a job is started."""
    bin_dir = tmp_path_factory.mktemp("bin")
    bodies = {"nohup": 'echo x >> "$STARTS"; exec "$@"', "mmseqs": "exit 0",
              "clustalo": "exit 0", "docker": "exit 0"}
    for name, body in bodies.items():
        (bin_dir / name).write_text(f"#!/bin/bash\n{body}\n")
        (bin_dir / name).chmod(0o755)
    return bin_dir


@pytest.fixture
def lab(tmp_path, monkeypatch, tools):
    """A fake server and home folder, and submit(job_type) to use them."""
    starts = tmp_path / "starts"
    starts.write_text("")
    (tmp_path / "db").touch()
    (tmp_path / "db_taxonomy").touch()
    fasta = tmp_path / "q.fasta"
    fasta.write_text(">q\nMAEGNTL\n")

    clock = SimpleNamespace(now=0, sleeps=[])
    fake_time = SimpleNamespace(
        monotonic=lambda: clock.now,
        sleep=lambda s: (clock.sleeps.append(s),
                         setattr(clock, "now", clock.now + s)))
    monkeypatch.setattr(base, "time", fake_time)

    server = LocalServer(dict(os.environ, STARTS=str(starts),
                              PATH=f"{tools}:{os.environ['PATH']}"))
    jobs = tmp_path / "remote"
    jobs.mkdir()

    def manager(cls):
        m = cls.__new__(cls)  # skip __init__, which would open a connection
        m.conn, m.remote_job_dir = server, str(jobs)
        m.local_job_db = tmp_path / "jobs.json"
        m.LOCAL_PROJECTS_DIR = tmp_path / "projects"
        m._setup_local_db()
        return m

    def submit(job_type, **kwargs):
        db = str(tmp_path / "db")
        if job_type == "search":
            return manager(MMseqsSearch).submit(str(fasta), db, "n", **kwargs)
        if job_type == "taxonomy":
            return manager(MMseqsTaxonomy).submit(str(fasta), db, "n", **kwargs)
        if job_type == "align":
            return manager(Align).submit(str(fasta), "n", **kwargs)
        if job_type == "embeddings":
            m = manager(ESMEmbeddings)
            m._ensure_docker_ready = lambda: None
            m._select_gpu = lambda gpu, *a, **k: 0
            m._resolve_docker_dir = lambda: (str(tmp_path), "beak", False)
            return m.submit(str(fasta), model="esm2_t6_8M_UR50D", **kwargs)
        m = manager(Pipeline)
        m.steps = []
        m.search(str(fasta), database=db)
        return m.execute("n")

    def records():
        return json.loads((tmp_path / "jobs.json").read_text())

    def starts_count():
        # The start command returns as soon as the job is in the background.
        deadline = time.monotonic() + 5
        while not starts.read_text() and time.monotonic() < deadline:
            time.sleep(0.02)
        return len(starts.read_text().split())

    yield SimpleNamespace(submit=submit, server=server, clock=clock, jobs=jobs,
                          records=records, starts=starts_count, manager=manager,
                          started=lambda: starts.read_text() != "")
    for pid_file in jobs.glob("*/pid.txt"):  # let the jobs finish
        for _ in range(250):
            if subprocess.run(["ps", "-p", pid_file.read_text().strip()],
                              capture_output=True).returncode:
                break
            time.sleep(0.02)


def _assert_one_complete_record(lab, job, job_type):
    (job_id, record), = lab.records().items()
    assert job_id == job
    assert lab.starts() == 1
    assert record["job_type"] == job_type
    assert record["status"] == "SUBMITTED"
    assert record["remote_path"] == str(lab.jobs / job)
    assert record["pid"] == (lab.jobs / job / "pid.txt").read_text().strip()
    assert "submitted_at" in record and "name" in record


@pytest.mark.parametrize("job_type", JOB_TYPES)
def test_lost_reply_does_not_start_the_job_twice(lab, job_type):
    # The case that lost jobs: the job starts, but the reply never arrives.
    lab.server.after["nohup"] = 2
    job = lab.submit(job_type)
    _assert_one_complete_record(lab, job, job_type)
    assert lab.clock.sleeps == [5, 10]


@pytest.mark.parametrize("drops", [0, 2])
def test_job_starts_after_drops_before_the_command_runs(lab, drops):
    lab.server.before["nohup"] = drops
    job = lab.submit("search")
    _assert_one_complete_record(lab, job, "search")


def test_job_is_not_lost_when_submit_gives_up(lab):
    lab.server.after["nohup"] = 99
    with pytest.raises(ConnectionError, match="may have started.*beak status"):
        lab.submit("search")
    assert lab.starts() == 1
    assert 120 <= lab.clock.now <= 180

    # The record has no pid, but the job can still be followed to its end.
    (job, record), = lab.records().items()
    assert record["pid"] is None
    m = lab.manager(RemoteJobManager)
    for _ in range(250):
        alive, lines = m._read_remote_state(record)
        if not alive:
            break
        time.sleep(0.02)
    assert {"COMPLETED", "FAILED"} & set(lines)


@pytest.mark.parametrize("when", ["before", "after"])
def test_drop_while_preparing(lab, when):
    getattr(lab.server, when).update({"[ -e": 1, "mkdir -p": 2})
    _assert_one_complete_record(lab, lab.submit("search"), "search")


def test_reuse_finds_a_job_when_submit_gives_up(lab, monkeypatch):
    # The advice for retrying is `--reuse`, so the tag it looks for has to
    # be saved even if submit() never returns.
    from beak.cli import _common
    monkeypatch.setattr(RemoteJobManager, "fingerprint", "abc123")
    lab.server.after["nohup"] = 99
    with pytest.raises(ConnectionError):
        lab.submit("search")
    (job, _), = lab.records().items()
    home = lab.jobs.parent / "home"
    (home / ".beak").mkdir(parents=True)
    shutil.copy(lab.jobs.parent / "jobs.json", home / ".beak" / "jobs.json")
    monkeypatch.setattr(_common.Path, "home", lambda: home)
    assert _common.find_reusable_job("abc123")["job_id"] == job


def test_giving_up_while_preparing_leaves_no_record(lab):
    lab.server.before["mkdir -p"] = 99
    with pytest.raises(ConnectionError, match="The job was not started"):
        lab.submit("search")
    assert not lab.started()
    assert lab.records() == {}


def test_drop_during_upload(lab):
    lab.server.put_errors = [EOFError(), OSError("Socket is closed")]
    job = lab.submit("align")
    assert lab.starts() == 1
    assert (lab.jobs / job / "input.fasta").exists()


def test_refused_upload_is_not_retried(lab):
    # What paramiko raises when the server's disk is full.
    lab.server.put_errors = [OSError("Failure")]
    with pytest.raises(RuntimeError, match="disk may be full"):
        lab.submit("align")
    assert lab.clock.sleeps == []


def test_server_that_cannot_start_the_job(lab):
    m = lab.manager(RemoteJobManager)
    m._upload = lambda *args: None  # leaves the job folder missing
    with pytest.raises(RuntimeError, match="did not start job j"):
        m._start_job("j", "#!/bin/bash\n", {"job_type": "search", "name": "n"})
    assert not lab.started()


def test_quiet_submit_prints_nothing(lab, capsys):
    lab.server.after["nohup"] = 1
    lab.submit("search", quiet=True)
    assert capsys.readouterr().out == ""


def test_frozen_upload_times_out(lab):
    m = lab.manager(RemoteJobManager)
    closed = threading.Event()
    lab.server.put = lambda local, remote: closed.wait(10)
    lab.server.close = closed.set
    m._REPLY_TIMEOUT_SECONDS = m._SUBMIT_OUTAGE_SECONDS = 0
    with pytest.raises(ConnectionError, match="no reply"):
        m._upload(str(m.local_job_db), "/nowhere")
    assert closed.is_set()


def test_cancel_finds_a_job_without_a_recorded_pid(lab):
    m = lab.manager(RemoteJobManager)
    lab.jobs.joinpath("j").mkdir()
    lab.server.after["nohup"] = 99
    with pytest.raises(ConnectionError):
        m._start_job("j", "#!/bin/bash\nsleep 30\n", {"name": "n"})
    pid = (lab.jobs / "j" / "pid.txt").read_text().strip()
    assert lab.starts() == 1
    m.cancel("j")
    assert subprocess.run(["ps", "-p", pid], capture_output=True).returncode
    assert lab.records()["j"]["status"] == "CANCELLED"


@pytest.mark.parametrize("flags", [[], ["--json"]])
def test_lost_connection_is_a_clean_error(monkeypatch, capsys, flags):
    import beak.cli as cli

    def lose(**kwargs):
        raise ConnectionError("Lost contact with the server")
    monkeypatch.setattr(cli.main, "main", lose)
    monkeypatch.setattr("sys.argv", ["beak", "search", *flags])
    with pytest.raises(SystemExit) as exit_info:
        cli.cli_entry()
    assert exit_info.value.code == 3
    out, err = capsys.readouterr()
    assert "Lost contact" in (out if flags else err)
    if flags:
        assert json.loads(out)["exit_code"] == 3
