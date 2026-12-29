"""Status checks, runtimes and wait() when the connection drops. No SSH."""

import subprocess
import threading
from contextlib import contextmanager
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest
from invoke.exceptions import ThreadException
from paramiko.ssh_exception import (
    AuthenticationException, NoValidConnectionsError, SSHException)

from beak.remote import base
from beak.remote.base import RemoteJobManager
from beak.remote.pipeline import Pipeline

RUNNING = "BEAK_ALIVE\nJob started: x\nSTARTED_EPOCH=1000\nRUNNING\nBEAK_END\n"
COMPLETED = ("BEAK_DEAD\nJob started: x\nSTARTED_EPOCH=1000\nRUNNING\n"
             "Job ended: x\nENDED_EPOCH=1240\nCOMPLETED\nBEAK_END\n")
DROP = OSError(49, "Can't assign requested address")


class FakeConn:
    """Answers each command with the next reply; the last one repeats."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.runs = self.closes = 0

    def run(self, command, **kwargs):
        self.runs += 1
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(stdout=reply, ok=True)

    def open(self):
        pass

    def close(self):
        self.closes += 1


class FakeTime:
    """Stands in for the time module, so waits take no real time."""

    def __init__(self):
        self.now = 0
        self.sleeps = []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


@pytest.fixture
def clock(monkeypatch):
    fake = FakeTime()
    monkeypatch.setattr(base, "time", fake)
    return fake


def _manager(conn, cls=RemoteJobManager):
    m = cls.__new__(cls)  # skip __init__, which would open a connection
    m.conn = conn
    m.db = {"j": {"name": "n", "pid": "1", "remote_path": "/r",
                  "status": "RUNNING", "submitted_at":
                  (datetime.now() - timedelta(hours=2)).isoformat()}}
    m._load_job_db = lambda: m.db

    @contextmanager
    def mutate():
        yield m.db
    m._mutate_job_db = mutate
    return m


class TestRuntime:
    def _runtime(self, status, lines, ago=7200):
        job = {"submitted_at":
               (datetime.now() - timedelta(seconds=ago)).isoformat()}
        return RemoteJobManager._compute_runtime(job, status, lines)

    @pytest.mark.parametrize("status", ["COMPLETED", "FAILED", "CANCELLED"])
    def test_finished_job_uses_recorded_times(self, status):
        lines = ["STARTED_EPOCH=1000", "ENDED_EPOCH=1240", status]
        assert self._runtime(status, lines) == "0:04:00"

    @pytest.mark.parametrize("lines", [
        ["RUNNING", "COMPLETED"],                       # before times existed
        ["STARTED_EPOCH=1000", "RUNNING"],              # killed outright
        ["STARTED_EPOCH=2000", "ENDED_EPOCH=1000"],     # clock moved back
        ["STARTED_EPOCH=", "ENDED_EPOCH=oops"],
    ])
    def test_finished_job_without_both_times_is_unknown(self, lines):
        assert self._runtime("COMPLETED", lines) == "unknown"

    def test_running_job_counts_from_submission(self):
        assert self._runtime("RUNNING", ["STARTED_EPOCH=1"], 90).startswith("0:01:3")

    def test_first_end_time_wins(self):
        # Cancelling a finished job appends a second end time.
        lines = ["STARTED_EPOCH=1000", "ENDED_EPOCH=1240", "COMPLETED",
                 "ENDED_EPOCH=9999", "CANCELLED"]
        assert self._runtime("COMPLETED", lines) == "0:04:00"


class TestStatusCheck:
    def test_completed_job(self):
        info = _manager(FakeConn(COMPLETED)).status("j")
        assert (info["status"], info["runtime"]) == ("COMPLETED", "0:04:00")

    def test_login_shell_output_is_ignored(self):
        info = _manager(FakeConn("Welcome!\n" + COMPLETED)).status("j")
        assert info["status"] == "COMPLETED"

    @pytest.mark.parametrize("reply", [
        "",                                       # dropped before any output
        "BEAK_DEAD\nJob started: x\nRUNNING\n",   # dropped part way through
        ThreadException([]),
    ])
    @pytest.mark.parametrize("method", ["status", "detailed_status"])
    def test_incomplete_reply_is_not_a_failed_job(self, reply, method):
        m = _manager(FakeConn(reply))
        before = dict(m.db["j"])
        with pytest.raises(ConnectionError):
            getattr(m, method)("j")
        assert m.db["j"] == before

    @pytest.mark.parametrize("alive", [True, False])
    @pytest.mark.parametrize("has_file", [True, False])
    def test_command_in_a_real_shell(self, tmp_path, alive, has_file):
        class Shell(FakeConn):
            def run(self, command, **kwargs):
                return SimpleNamespace(stdout=subprocess.run(
                    ["bash", "-c", command], capture_output=True,
                    text=True).stdout)

        if has_file:
            (tmp_path / "status.txt").write_text("Job started: x\nRUNNING\n")
        proc = subprocess.Popen(["sleep", "30"])
        try:
            if not alive:
                proc.kill()
                proc.wait()
            m = _manager(Shell(""))
            state = m._read_remote_state(
                {"pid": proc.pid, "remote_path": str(tmp_path)})
        finally:
            proc.kill()
            proc.wait()
        lines = ["Job started: x", "RUNNING"] if has_file else ["NO_STATUS"]
        assert state == (alive, lines)


    def test_frozen_connection_times_out_and_is_closed(self):
        # A laptop that slept: the connection looks open but never answers.
        class Frozen(FakeConn):
            closed = threading.Event()

            def run(self, command, **kwargs):
                self.closed.wait(10)
                raise EOFError

            def close(self):
                self.closed.set()

        m = _manager(Frozen(""))
        m._STATUS_TIMEOUT_SECONDS = 0.05
        with pytest.raises(ConnectionError, match="no reply"):
            m.status("j")
        assert m.conn.closed.is_set()


class TestWait:
    @pytest.mark.parametrize("drop", [
        DROP, EOFError(), SSHException("SSH session not active"), "",
        NoValidConnectionsError({("10.0.0.1", 22): OSError("unreachable")})])
    def test_reconnects_and_finishes(self, clock, drop):
        conn = FakeConn(RUNNING, drop, drop, COMPLETED)
        assert _manager(conn).wait("j", verbose=False) == "COMPLETED"
        assert conn.closes == 2
        assert clock.sleeps == [30, 5, 10]

    def test_drop_message_gives_a_reason(self, clock, capsys):
        _manager(FakeConn(EOFError(), COMPLETED)).wait("j")
        assert "Connection dropped (EOFError)" in capsys.readouterr().out

    def test_outlasts_a_nine_minute_outage(self, clock):
        conn = FakeConn(DROP)
        m = _manager(conn)
        original = conn.run

        def run(command, **kwargs):
            if clock.now >= 540:
                conn.replies = [COMPLETED]
            return original(command, **kwargs)
        conn.run = run
        assert m.wait("j", verbose=False) == "COMPLETED"

    def test_gives_up_after_ten_minutes(self, clock):
        with pytest.raises(ConnectionError, match="10 minutes.*may still be running"):
            _manager(FakeConn(DROP)).wait("j", verbose=False)
        assert 600 <= clock.now <= 660

    def test_separate_drops_do_not_add_up(self, clock):
        replies = [DROP, RUNNING] * 200 + [COMPLETED]
        assert _manager(FakeConn(*replies)).wait("j", verbose=False) == "COMPLETED"

    @pytest.mark.parametrize("error", [
        AuthenticationException("denied"),
        SSHException("No authentication methods available"),
        FileNotFoundError("id_ed25519"),
        ValueError("a bug, not a dropped connection"),
    ])
    def test_other_errors_are_raised_at_once(self, clock, error):
        conn = FakeConn(error)
        with pytest.raises(type(error)):
            _manager(conn).wait("j", verbose=False)
        assert conn.runs == 1
        assert clock.sleeps == []

    def test_unknown_job(self, clock, capsys):
        assert _manager(FakeConn("")).wait("missing") == "UNKNOWN"
        assert "Job unknown" in capsys.readouterr().out

    def test_unknown_runtime_reads_sensibly(self, clock, capsys):
        _manager(FakeConn("BEAK_DEAD\nCOMPLETED\nBEAK_END\n")).wait("j")
        assert capsys.readouterr().out.endswith("✓ Job completed\n")


class TestPipelineWait:
    def test_reconnects_then_downloads(self, clock):
        m = _manager(FakeConn(RUNNING, DROP, COMPLETED), Pipeline)
        m.get_results = lambda job_id: f"results of {job_id}"
        assert m.wait("j", verbose=False) == "results of j"

    def test_returns_when_cancelled(self, clock):
        m = _manager(FakeConn(RUNNING, "BEAK_DEAD\nCANCELLED\nBEAK_END\n"), Pipeline)
        assert m.wait("j", verbose=False) == "CANCELLED"
