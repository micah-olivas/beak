"""Run the database probe's shell function against files on disk."""

import shlex
import subprocess

import pytest

from beak.remote.base import _DB_PROBE_FN, _parse_db_probe


@pytest.mark.parametrize("files,state", [
    ({"db": "x", "db.dbtype": "x", "db.index": "0"}, "ready"),
    ({"db": "", "db.dbtype": "x", "db.index": ""}, "empty"),
    ({"db": ">seq\nMA\n"}, "fasta"),
    ({"db": "x", "db.0": "x", "db_h.dbtype": "x"}, "incomplete"),
    ({"db": "x", "db.dbtype": "x"}, "incomplete"),
    ({}, None),
])
def test_state(tmp_path, files, state):
    for name, text in files.items():
        (tmp_path / name).write_text(text)
    cmd = f"{_DB_PROBE_FN}; _bkdb mydb {shlex.quote(str(tmp_path / 'db'))}"
    out = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True).stdout
    entry = _parse_db_probe(out)["mydb"]
    assert entry["found"] == bool(files)
    assert entry["state"] == state
    assert entry["usable"] == (state == "ready")
