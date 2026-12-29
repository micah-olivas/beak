"""`BeakProject.record_job_provenance` copies a job's settings into the manifest."""

import json

from beak.project.manifest import read_manifest, write_manifest
from beak.project.project import BeakProject


def _project(tmp_path):
    path = tmp_path / "Demo"
    path.mkdir()
    write_manifest(path / "beak.project.toml", {
        "project": {"name": "Demo"},
        "homologs": {"active": "Broad", "sets": [{"name": "Broad", "remote": {"search_job_id": "abc12345"}}]},
    })
    return BeakProject(path)


def test_search_settings_land_in_the_set(tmp_path):
    jobs = tmp_path / "jobs.json"
    jobs.write_text(json.dumps({"abc12345": {
        "job_type": "search", "name": "hAcyP1_broad", "database": "uniref90", "preset": "broad",
        "parameters": {"s": 7.5, "e": 0.001, "num_iterations": 2}, "pid": "123", "status": "SUBMITTED",
    }}))
    project = _project(tmp_path)
    assert project.record_job_provenance("Broad", "search", "abc12345", jobs_db=jobs)
    remote = read_manifest(project.path / "beak.project.toml")["homologs"]["sets"][0]["remote"]
    assert remote["search_job_id"] == "abc12345"            # untouched
    job = remote["search_job"]
    assert job["preset"] == "broad" and job["parameters"]["num_iterations"] == 2
    assert job["job_id"] == "abc12345" and "pid" not in job and "status" not in job


def test_unknown_job_writes_nothing(tmp_path):
    jobs = tmp_path / "jobs.json"
    jobs.write_text("{}")
    project = _project(tmp_path)
    assert not project.record_job_provenance("Broad", "search", "missing0", jobs_db=jobs)
    assert "search_job" not in read_manifest(project.path / "beak.project.toml")["homologs"]["sets"][0]["remote"]


def test_none_parameters_are_left_out(tmp_path):
    # TOML has no null; a None used to raise after the job was submitted.
    jobs = tmp_path / "jobs.json"
    jobs.write_text(json.dumps({"abc12345": {
        "job_type": "search", "preset": None, "parameters": {"s": 7.5, "threads": None},
    }}))
    project = _project(tmp_path)
    assert project.record_job_provenance("Broad", "search", "abc12345", jobs_db=jobs)
    job = read_manifest(project.path / "beak.project.toml")["homologs"]["sets"][0]["remote"]["search_job"]
    assert job["parameters"] == {"s": 7.5} and "preset" not in job
