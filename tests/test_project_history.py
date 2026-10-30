"""Tests for the append-only run history (`<project>/history.toml`).

The file exists because `~/.beak/jobs.json` — the only place a remote
job's full parameter set lives — is deleted by scratch cleanup as soon
as the artefact has been pulled. These tests pin the properties that
make history a trustworthy record of that vanished state:

- Appends accumulate; nothing overwrites an earlier run.
- Concurrent appends both survive (the lost-update race).
- A job record's parameters are lifted intact before cleanup runs.
- Hostile values (None, numpy scalars, Path) don't abort a write,
  because a failed history write blocks the pull that triggered it.
"""

import threading
from datetime import datetime
from pathlib import Path

import pytest

from beak.project.history import (
    artefact,
    fields_from_job,
    next_run_id,
    read_runs,
    record_run,
)


def test_appends_accumulate_in_order(tmp_path):
    """Each record adds a run; earlier runs keep their fields."""
    record_run(tmp_path, "homologs.search", tool="mmseqs",
               params={"s": 8.5})
    record_run(tmp_path, "homologs.align", tool="clustalo")
    record_run(tmp_path, "homologs.filter", tool="beak",
               params={"min_length": 120})

    runs = read_runs(tmp_path)
    assert [r["action"] for r in runs] == [
        "homologs.search", "homologs.align", "homologs.filter",
    ]
    assert [r["id"] for r in runs] == ["run_0001", "run_0002", "run_0003"]
    # The first run's params survived two later appends.
    assert runs[0]["params"] == {"s": 8.5}


def test_ids_never_reuse_after_manual_deletion(tmp_path):
    """Ids come from the max, not the count.

    A user pruning a run by hand must not cause the next append to
    mint an id that already appears in someone's notes.
    """
    for _ in range(3):
        record_run(tmp_path, "homologs.search")

    assert next_run_id([{"id": "run_0003"}]) == "run_0004"
    assert next_run_id([{"id": "run_0009"}, {"id": "run_0002"}]) == "run_0010"
    # Non-conforming ids are skipped rather than crashing the append.
    assert next_run_id([{"id": "legacy"}, {"id": "run_0004"}]) == "run_0005"


def test_concurrent_appends_do_not_lose_a_run(tmp_path):
    """Two threads appending at once must both land.

    Without holding the lock across the *read* as well as the write,
    both threads read N runs and both write N+1 — the classic lost
    update, and a silently incomplete provenance record.
    """
    n_threads = 8
    barrier = threading.Barrier(n_threads)
    errors = []

    def append(i):
        try:
            barrier.wait()
            record_run(tmp_path, "homologs.search", params={"worker": i})
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=append, args=(i,))
               for i in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    runs = read_runs(tmp_path)
    assert len(runs) == n_threads
    # Every worker is represented exactly once, and no id collides.
    assert sorted(r["params"]["worker"] for r in runs) == list(range(n_threads))
    assert len({r["id"] for r in runs}) == n_threads


def test_empty_and_missing_history_read_as_no_runs(tmp_path):
    assert read_runs(tmp_path) == []
    (tmp_path / "history.toml").write_text("")
    assert read_runs(tmp_path) == []


def test_corrupt_history_never_raises_on_read(tmp_path):
    """A mangled history file must not make a project unopenable."""
    (tmp_path / "history.toml").write_text("[[run]]\nthis is not = = toml")
    assert read_runs(tmp_path) == []


def test_corrupt_history_is_preserved_not_overwritten(tmp_path):
    """Appending onto an unreadable file quarantines the old bytes.

    Silently starting a fresh file would destroy whatever record was
    recoverable from the damaged one.
    """
    path = tmp_path / "history.toml"
    path.write_text("[[run]]\nbroken = = =")
    record_run(tmp_path, "homologs.search")

    salvaged = list(tmp_path.glob("history.toml.corrupt-*"))
    assert len(salvaged) == 1
    assert "broken" in salvaged[0].read_text()
    assert [r["action"] for r in read_runs(tmp_path)] == ["homologs.search"]


def test_none_and_empty_values_are_dropped_not_written(tmp_path):
    """tomli_w cannot serialize None; a stray None must not abort the write.

    `project.init` passes `uniprot_id=None` whenever the target came
    from a file, so this is the common path, not an edge case.
    """
    record_run(
        tmp_path, "project.init", tool="beak",
        params={"source": "file", "uniprot_id": None, "length": 546},
    )
    run = read_runs(tmp_path)[0]
    assert run["params"] == {"source": "file", "length": 546}


def test_exotic_values_are_coerced_rather_than_raising(tmp_path):
    """A value tomli_w has no encoder for gets stringified.

    History is written before remote scratch cleanup, so an exception
    here would block the pull entirely. A stringified value records
    what happened; a crash records nothing.
    """
    np = pytest.importorskip("numpy")

    record_run(
        tmp_path, "embeddings.compute",
        params={
            "layer": np.int64(33),
            "threshold": np.float64(0.5),
            "path": Path("/srv/db/UniProtKB"),
            "opaque": object(),
        },
    )
    params = read_runs(tmp_path)[0]["params"]
    assert params["layer"] == 33
    assert params["threshold"] == pytest.approx(0.5)
    assert params["path"] == "/srv/db/UniProtKB"
    assert isinstance(params["opaque"], str)


def test_nested_tables_come_after_scalars(tmp_path):
    """Scalar keys must serialize before sub-tables.

    TOML puts every key after a `[run.params]` header *inside* that
    table. If `record_run` emitted params before, say, `job_id`, the
    job id would silently reappear as `params.job_id` on read.
    """
    record_run(
        tmp_path, "homologs.search", tool="mmseqs", job_id="a9fb17ad",
        params={"s": 8.5}, database={"name": "uniprotkb"},
        outputs=[{"path": "homologs/sets/x/sequences.fasta",
                  "n_records": 7013}],
    )
    run = read_runs(tmp_path)[0]
    assert run["job_id"] == "a9fb17ad"
    assert run["tool"] == "mmseqs"
    assert run["params"] == {"s": 8.5}
    assert run["database"] == {"name": "uniprotkb"}
    assert run["outputs"][0]["n_records"] == 7013
    assert "job_id" not in run["params"]


def test_fields_from_job_lifts_the_full_parameter_set():
    """The whole point: params survive the job record's deletion.

    Shape taken from a real `~/.beak/jobs.json` search entry.
    """
    record = {
        "job_type": "search",
        "name": "hAcyP2_UniProtKB_exhaustive_search",
        "database": "uniprotkb",
        "database_path": "/srv/protein_sequence_databases/UniProtKB",
        "remote_path": "/home/mbolivas/beak_jobs/a9f50c62",
        "submitted_at": "2025-11-17T23:11:35.221008",
        "status": "COMPLETED",
        "preset": "exhaustive",
        "parameters": {
            "s": 8.5, "e": 10, "max_seqs": 100000,
            "min_seq_id": 0.15, "c": 0.3, "cov_mode": 0, "threads": 30,
        },
    }

    fields = fields_from_job("a9f50c62", record)

    assert fields["tool"] == "mmseqs"
    assert fields["job_id"] == "a9f50c62"
    assert fields["database"] == {
        "name": "uniprotkb",
        "path": "/srv/protein_sequence_databases/UniProtKB",
    }
    # `preset` lives beside `parameters`, not inside it — it must be
    # folded in, since it's what a user reaches for first.
    assert fields["params"]["preset"] == "exhaustive"
    assert fields["params"]["s"] == 8.5
    assert fields["params"]["max_seqs"] == 100000
    assert fields["started_at"] == datetime(2025, 11, 17, 23, 11, 35, 221008)


def test_fields_from_job_resolves_alignment_binary():
    """`align` fans out over three binaries; the record names which."""
    for algorithm in ("clustalo", "mafft", "muscle"):
        fields = fields_from_job("b9971153", {
            "job_type": "align",
            "algorithm": algorithm,
            "output_format": "fasta",
            "parameters": {"threads": 8},
        })
        assert fields["tool"] == algorithm
        assert fields["params"]["output_format"] == "fasta"


def test_fields_from_job_resolves_the_right_pipeline_step():
    """A pipeline stamps one job_id onto several layers.

    Its parameters live in a `steps` array rather than a flat
    `parameters` dict, so without the action the search settings and
    the alignment settings are indistinguishable — and a pipeline pull
    would record no settings at all.
    """
    record = {
        "job_type": "pipeline",
        "remote_path": "/home/mbolivas/beak_jobs/d5a77a2d",
        "submitted_at": "2025-11-17T23:26:48.213851",
        "steps": [
            {"type": "search", "params": {"database": "uniprotkb",
                                          "preset": "exhaustive",
                                          "threads": 30}},
            {"type": "taxonomy", "params": {"database": "uniprotkb"}},
            {"type": "align", "params": {"output_format": "fasta"}},
        ],
    }

    search = fields_from_job("d5a77a2d", record, "homologs.search")
    assert search["tool"] == "mmseqs"
    assert search["params"] == {"threads": 30, "preset": "exhaustive"}
    assert search["database"] == {"name": "uniprotkb"}

    align = fields_from_job("d5a77a2d", record, "homologs.align")
    assert align["tool"] == "clustalo"
    assert align["params"] == {"output_format": "fasta"}
    assert "database" not in align

    tax = fields_from_job("d5a77a2d", record, "taxonomy.lca")
    assert tax["database"] == {"name": "uniprotkb"}

    # No action, or an action the pipeline has no step for, falls back
    # to the outer record rather than guessing a step.
    assert "params" not in fields_from_job("d5a77a2d", record)
    assert "params" not in fields_from_job("d5a77a2d", record, "domains.scan")


def test_fields_from_job_tolerates_a_missing_record():
    """A cleaned-up or corrupt jobs.json still yields a usable entry."""
    fields = fields_from_job("deadbeef", {})
    assert fields["job_id"] == "deadbeef"
    assert "tool" not in fields
    assert "params" not in fields


def test_artefact_paths_are_project_relative(tmp_path):
    """Absolute paths would break as soon as a project is moved."""
    target = tmp_path / "homologs" / "sets" / "Extensive" / "sequences.fasta"
    target.parent.mkdir(parents=True)
    target.write_text(">a\nMKV\n")

    entry = artefact(tmp_path, target, n_records=1)
    assert entry["path"] == "homologs/sets/Extensive/sequences.fasta"
    assert entry["n_records"] == 1
    assert entry["bytes"] == len(">a\nMKV\n")


def test_artefact_sums_directories_recursively_and_skips_the_hash(tmp_path):
    """`stat()` on a directory sizes the entry, not the tree.

    Directories get no sha256 — walking a multi-GB embeddings dir to
    hash it would stall the pull that is recording it.
    """
    d = tmp_path / "embeddings" / "Extensive" / "esm2"
    (d / "nested").mkdir(parents=True)
    (d / "a.pkl").write_bytes(b"x" * 100)
    (d / "nested" / "b.pkl").write_bytes(b"y" * 50)

    entry = artefact(tmp_path, d, n_records=2)
    assert entry["n_records"] == 2
    assert entry["bytes"] == 150
    assert "sha256" not in entry


def test_artefact_records_a_file_that_was_never_written(tmp_path):
    """A missing output is still worth recording as intended output."""
    entry = artefact(tmp_path, tmp_path / "residue_table.parquet")
    assert entry["path"] == "residue_table.parquet"
    assert "bytes" not in entry


def test_artefact_hashes_files_so_versions_are_identifiable(tmp_path):
    """The sha256 is what pins *which version* of a file a run touched."""
    import hashlib

    target = tmp_path / "homologs" / "sets" / "X" / "sequences.fasta"
    target.parent.mkdir(parents=True)
    payload = b">a\nMKV\n>b\nMKL\n"
    target.write_bytes(payload)

    entry = artefact(tmp_path, target, n_records=2)
    assert entry["sha256"] == hashlib.sha256(payload).hexdigest()

    # Same content in a different project resolves to the same hash, so
    # two projects can be told to share an input.
    other = tmp_path / "copy.fasta"
    other.write_bytes(payload)
    assert artefact(tmp_path, other)["sha256"] == entry["sha256"]

    target.write_bytes(payload + b">c\nMKQ\n")
    assert artefact(tmp_path, target)["sha256"] != entry["sha256"]


def test_artefact_skips_the_hash_above_the_size_cap(tmp_path, monkeypatch):
    """Hashing runs on the pull path; a multi-GB tarball must not stall it."""
    import beak.project.history as history_mod

    big = tmp_path / "embeddings.tar.gz"
    big.write_bytes(b"z" * 4096)
    monkeypatch.setattr(history_mod, "MAX_HASH_BYTES", 1024)

    entry = history_mod.artefact(tmp_path, big)
    assert entry["bytes"] == 4096
    assert "sha256" not in entry


def test_commands_and_invocation_round_trip(tmp_path):
    """Both are recorded verbatim — a command is only useful if runnable."""
    commands = [
        "mmseqs createdb /j/query.fasta /j/queryDB --dbtype 1",
        "mmseqs search /j/queryDB /srv/db/UniProtKB /j/resultDB /j/tmp -s 8.5",
    ]
    record_run(tmp_path, "homologs.search", tool="mmseqs",
               commands=commands,
               invocation="beak search target.fasta --db uniprotkb")

    run = read_runs(tmp_path)[0]
    assert run["commands"] == commands
    assert run["invocation"] == "beak search target.fasta --db uniprotkb"


def test_blank_commands_are_dropped(tmp_path):
    """A script whose tool lines all got stripped must not leave debris."""
    record_run(tmp_path, "homologs.align", commands=["", "  ", "clustalo -i x"])
    assert read_runs(tmp_path)[0]["commands"] == ["clustalo -i x"]
    record_run(tmp_path, "homologs.align", commands=["", "  "])
    assert "commands" not in read_runs(tmp_path)[1]


def test_current_invocation_is_a_runnable_line():
    """argv[0] is reduced to the program name, and args are quoted."""
    import sys
    from beak.project.history import current_invocation

    original = sys.argv
    try:
        sys.argv = ["/opt/homebrew/bin/beak", "project", "history",
                    "My Project", "--action", "homologs.search"]
        assert current_invocation() == (
            "beak project history 'My Project' --action homologs.search"
        )
    finally:
        sys.argv = original


def test_fields_from_job_lifts_commands_and_invocation():
    """Both die with the job record, so they must be lifted before cleanup."""
    fields = fields_from_job("a9fb17ad", {
        "job_type": "search",
        "parameters": {"s": 8.5},
        "commands": ["mmseqs createdb q qDB", "mmseqs search qDB db out tmp"],
        "invocation": "beak search t.fasta --db uniprotkb --preset exhaustive",
    })
    assert fields["commands"] == ["mmseqs createdb q qDB",
                                  "mmseqs search qDB db out tmp"]
    assert fields["invocation"].startswith("beak search")


def test_fields_from_job_attributes_commands_to_the_running_tool():
    """A pipeline script issues several tools; each run claims only its own.

    Attributing the mmseqs calls to the alignment run would misreport
    what produced the alignment.
    """
    record = {
        "job_type": "pipeline",
        "commands": [
            "mmseqs createdb /j/q.fasta /j/queryDB",
            "mmseqs search /j/queryDB /srv/db /j/resultDB /j/tmp -s 8.5",
            "clustalo -i /j/hits.fasta -o /j/alignment.fasta --outfmt=fa",
        ],
        "steps": [
            {"type": "search", "params": {"database": "uniprotkb"}},
            {"type": "align", "params": {"output_format": "fasta"}},
        ],
    }

    search = fields_from_job("d5a77a2d", record, "homologs.search")
    assert all(c.startswith("mmseqs") for c in search["commands"])
    assert len(search["commands"]) == 2

    align = fields_from_job("d5a77a2d", record, "homologs.align")
    assert align["commands"] == [
        "clustalo -i /j/hits.fasta -o /j/alignment.fasta --outfmt=fa"
    ]


def test_fields_from_job_keeps_unattributable_commands():
    """The embeddings command runs under `docker`, not under `esm`.

    An empty match means "cannot attribute", not "nothing ran", so the
    commands are kept rather than silently dropped.
    """
    fields = fields_from_job("fbf45b03", {
        "job_type": "embeddings",
        "commands": ["docker compose exec -T embeddings python "
                     "/app/generate_embeddings.py --model esm2_t33_650M_UR50D"],
    })
    assert fields["tool"] == "esm"
    assert len(fields["commands"]) == 1
    assert "generate_embeddings.py" in fields["commands"][0]


def test_verify_outputs_detects_a_changed_file(tmp_path):
    from beak.project.history import verify_outputs

    fasta = tmp_path / "hits.fasta"
    fasta.write_bytes(b">a\nMKV\n")
    record_run(tmp_path, "homologs.search",
               outputs=[artefact(tmp_path, fasta, n_records=1)])

    assert [r["status"] for r in verify_outputs(tmp_path)] == ["ok"]

    fasta.write_bytes(b">a\nMKVQ\n")
    row = verify_outputs(tmp_path)[0]
    assert row["status"] == "changed"
    assert row["actual_sha256"] != row["recorded_sha256"]

    fasta.unlink()
    assert verify_outputs(tmp_path)[0]["status"] == "missing"


def test_verify_outputs_marks_rewritten_paths_superseded(tmp_path):
    """Append-only means an earlier run legitimately no longer matches.

    After a filter rewrites sequences.fasta, the search that originally
    produced it must not be reported as a corruption.
    """
    from beak.project.history import verify_outputs

    fasta = tmp_path / "sequences.fasta"
    fasta.write_bytes(b">a\nMKV\n>b\nM\n")
    record_run(tmp_path, "homologs.search",
               outputs=[artefact(tmp_path, fasta, n_records=2)])

    fasta.write_bytes(b">a\nMKV\n")
    record_run(tmp_path, "homologs.filter",
               outputs=[artefact(tmp_path, fasta, n_records=1)])

    rows = verify_outputs(tmp_path)
    assert [(r["action"], r["status"]) for r in rows] == [
        ("homologs.search", "superseded"),
        ("homologs.filter", "ok"),
    ]


def test_verify_outputs_reports_unhashed_entries_distinctly(tmp_path):
    """A directory output has no hash; that is not a failure."""
    from beak.project.history import verify_outputs

    d = tmp_path / "embeddings"
    d.mkdir()
    (d / "a.pkl").write_bytes(b"x")
    record_run(tmp_path, "embeddings.compute",
               outputs=[artefact(tmp_path, d, n_records=1)])

    assert verify_outputs(tmp_path)[0]["status"] == "unhashed"


def test_status_defaults_to_completed_and_is_overridable(tmp_path):
    record_run(tmp_path, "homologs.search")
    record_run(tmp_path, "homologs.align", status="failed",
               note="clustalo exited 1")
    runs = read_runs(tmp_path)
    assert runs[0]["status"] == "completed"
    assert runs[1]["status"] == "failed"
    assert runs[1]["note"] == "clustalo exited 1"
