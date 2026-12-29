"""BeakSession.pipeline builds without SSH and starts empty on each access."""

from types import SimpleNamespace

import pytest

from beak.remote import session as session_mod
from beak.remote.base import RemoteJobManager
from beak.remote.pipeline import Pipeline


class _DummyConnection:
    """Stands in for fabric.Connection; records commands, never connects."""

    def __init__(self, *args, **kwargs):
        self.host = kwargs.get("host", "dummy")
        self.commands = []

    def run(self, cmd, **kwargs):
        self.commands.append(cmd)
        return SimpleNamespace(stdout="/home/dummy\n", ok=True)


@pytest.fixture
def session(monkeypatch):
    monkeypatch.setattr(session_mod, "Connection", _DummyConnection)
    monkeypatch.setattr(RemoteJobManager, "_setup_local_db", lambda self: None)
    monkeypatch.setattr(RemoteJobManager, "_setup_projects_dir", lambda self: None)
    return session_mod.BeakSession(
        host="dummy", user="dummy", key_path="~/.ssh/none",
        remote_job_dir="/scratch/beak_jobs",
    )


def test_pipeline_builds_from_session(session):
    p = session.pipeline
    assert isinstance(p, Pipeline)
    assert p.conn is session._conn
    assert p.remote_job_dir == "/scratch/beak_jobs"


def test_pipeline_is_fresh_on_each_access(session):
    first = session.pipeline.search("q.fasta", database="uniref90").align()
    assert len(first.steps) == 2

    second = session.pipeline
    assert second is not first
    assert second.steps == []
