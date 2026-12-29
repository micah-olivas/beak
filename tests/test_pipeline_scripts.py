"""Unit tests for remote/pipeline_scripts.py — pure bash-string builders."""

import subprocess
import sys

import pytest

from beak.remote.pipeline import PipelineStep
from beak.remote.pipeline_scripts import (
    generate_search_commands,
    generate_filter_commands,
    generate_taxonomy_commands,
    generate_align_commands,
    generate_tree_commands,
    generate_embeddings_commands,
)


DB_BASE = "/srv/dbs"
STEP_DIR = "/remote/job/01_search"
REMOTE_PATH = "/remote/job"
INPUT = "input.fasta"


def _step(step_type, params):
    return PipelineStep(
        step_type=step_type,
        step_name=f"{step_type}_0",
        params=dict(params),  # copy — PipelineStep mutates via pop
    )


class TestGenerateSearchCommands:
    def _run(self, params):
        return generate_search_commands(
            _step('search', params), STEP_DIR, INPUT, "00_search_output", REMOTE_PATH, DB_BASE
        )

    def test_includes_core_mmseqs_stages(self):
        cmds = "\n".join(self._run({'database': 'uniref90'}))
        assert 'mmseqs createdb' in cmds
        assert 'mmseqs search' in cmds
        assert 'mmseqs convertalis' in cmds
        assert 'mmseqs createseqfiledb' in cmds

    def test_expands_known_database_to_base_path(self):
        cmds = "\n".join(self._run({'database': 'uniref90'}))
        assert DB_BASE in cmds

    def test_absolute_database_path_passes_through(self):
        cmds = "\n".join(self._run({'database': '/custom/path/db'}))
        assert '/custom/path/db' in cmds
        assert f"{DB_BASE}//" not in cmds  # wasn't joined to base

    def test_preset_parameters_are_merged_in(self):
        # The 'fast' preset should contribute at least one --flag to the command
        cmds = "\n".join(self._run({'database': 'uniref90', 'preset': 'fast'}))
        assert '--' in cmds

    def test_output_name_used_for_hit_fasta(self):
        cmds = "\n".join(self._run({'database': 'uniref90'}))
        assert '00_search_output.fasta' in cmds

    def test_cleanup_at_end(self):
        cmds = self._run({'database': 'uniref90'})
        assert any('rm -rf' in line for line in cmds)


class TestGenerateFilterCommands:
    def _run(self, params):
        return generate_filter_commands(
            _step('filter', params), STEP_DIR, INPUT, REMOTE_PATH
        )

    def _filter(self, tmp_path, fasta, **params):
        """Run the generated commands; return the surviving headers."""
        (tmp_path / "in.fasta").write_text(fasta)
        cmds = generate_filter_commands(
            _step('filter', params), str(tmp_path), str(tmp_path / "in.fasta"),
            str(tmp_path))
        # -I -S hides installed packages: the server has only plain Python.
        script = "set -e\nCONTEXT=()\n" + "\n".join(cmds).replace(
            "python3 ", f"{sys.executable} -I -S ")
        subprocess.run(["bash", "-c", script], check=True, capture_output=True)
        text = (tmp_path / "filtered.fasta").read_text()
        return [line[1:] for line in text.splitlines() if line.startswith(">")]

    FASTA = (">short x=1\nMKC\n>long\nMKCAAC\nWWWW\n>copy\nMKCAACWWWW\n"
             ">gappy\nMKXX-AACWW\n>empty\n")

    @pytest.mark.parametrize("params,kept", [
        ({}, ["short x=1", "long", "copy", "gappy", "empty"]),
        ({"size": (4, 10)}, ["long", "copy", "gappy"]),
        ({"size": [3, 3]}, ["short x=1"]),
        ({"motif": "C.{2}C"}, ["long", "copy"]),
        ({"deduplicate": True}, ["short x=1", "long", "gappy", "empty"]),
        ({"remove_fragments": True}, ["short x=1", "long", "copy"]),
        ({"max_sequences": 2}, ["long", "copy"]),
        ({"deduplicate": True, "remove_fragments": True, "max_sequences": 1},
         ["long"]),
        ({"size": (500, 900)}, []),
    ])
    def test_filters(self, tmp_path, params, kept):
        assert self._filter(tmp_path, self.FASTA, **params) == kept

    def test_sequences_are_unchanged(self, tmp_path):
        self._filter(tmp_path, ">a b\n" + "MKT" * 50 + "\n")
        lines = (tmp_path / "filtered.fasta").read_text().splitlines()
        assert lines[0] == ">a b"
        assert "".join(lines[1:]) == "MKT" * 50
        assert max(map(len, lines)) == 60

    def test_motif_with_quotes_is_safe(self, tmp_path):
        assert self._filter(tmp_path, ">a\nMK\n", motif="['\"]|MK") == ["a"]

    def test_options_that_do_nothing_are_refused(self):
        from beak.remote.pipeline import Pipeline
        p = Pipeline.__new__(Pipeline)
        p.steps = []
        with pytest.raises(ValueError, match="taxonomic_level"):
            p.filter(taxonomic_level="Bacteria")
        p.filter(size=(50, 200), deduplicate=True)
        assert len(p.steps) == 1


class TestGenerateTaxonomyCommands:
    def _run(self, params):
        return generate_taxonomy_commands(
            _step('taxonomy', params), STEP_DIR, INPUT, REMOTE_PATH, DB_BASE
        )

    def test_core_mmseqs_taxonomy_stages(self):
        cmds = "\n".join(self._run({'database': 'uniprotkb'}))
        assert 'mmseqs createdb' in cmds
        assert 'mmseqs taxonomy' in cmds
        assert 'mmseqs createtsv' in cmds

    def test_tax_lineage_flag_emitted_by_default(self):
        cmds = "\n".join(self._run({'database': 'uniprotkb'}))
        assert '--tax-lineage 1' in cmds

    def test_tax_lineage_can_be_disabled(self):
        cmds = "\n".join(self._run({'database': 'uniprotkb', 'tax_lineage': False}))
        assert '--tax-lineage 1' not in cmds


class TestGenerateAlignCommands:
    def _run(self, params):
        return generate_align_commands(
            _step('align', params), STEP_DIR, INPUT, REMOTE_PATH
        )

    def test_default_algorithm_is_clustalo(self):
        cmds = "\n".join(self._run({}))
        assert 'clustalo' in cmds

    def test_mafft_dispatch(self):
        cmds = "\n".join(self._run({'algorithm': 'mafft'}))
        assert 'mafft' in cmds

    def test_muscle_dispatch(self):
        cmds = "\n".join(self._run({'algorithm': 'muscle'}))
        assert 'muscle' in cmds

    def test_seqkit_fallback_awk_present(self):
        # The pre-filter must work whether or not seqkit is installed
        cmds = "\n".join(self._run({}))
        assert 'command -v seqkit' in cmds
        assert 'awk' in cmds


class TestGenerateTreeCommands:
    def _run(self, params):
        return generate_tree_commands(
            _step('tree', params), STEP_DIR, INPUT, REMOTE_PATH
        )

    def test_iqtree_fallback_chain(self):
        cmds = "\n".join(self._run({}))
        assert 'iqtree2' in cmds
        assert 'iqtree' in cmds  # fallback branch

    def test_missing_iqtree_emits_placeholder(self):
        cmds = "\n".join(self._run({}))
        assert "'(iqtree not available)'" in cmds
        assert 'tree.nwk' in cmds


class TestGenerateEmbeddingsCommands:
    def _run(self, params):
        return generate_embeddings_commands(
            _step('embeddings', params), STEP_DIR, INPUT, REMOTE_PATH, '/remote'
        )

    def test_docker_compose_exec_used(self):
        cmds = "\n".join(self._run({}))
        assert 'docker compose' in cmds and 'exec' in cmds

    def test_project_name_is_consistent_across_users(self):
        # All beak users must land on the same docker compose project so
        # `exec` hits the shared service regardless of working directory.
        cmds = "\n".join(self._run({}))
        assert '--project-name beak' in cmds

    def test_custom_docker_dir_used_when_provided(self):
        from beak.remote.pipeline_scripts import generate_embeddings_commands
        cmds = "\n".join(generate_embeddings_commands(
            _step('embeddings', {}), STEP_DIR, INPUT, REMOTE_PATH,
            '/remote', docker_dir='/srv/beak_docker', project_name='beak',
        ))
        assert 'cd /srv/beak_docker' in cmds

    def test_default_model_is_esm2(self):
        cmds = "\n".join(self._run({}))
        assert 'esm2_t33_650M_UR50D' in cmds

    def test_custom_model_propagates(self):
        cmds = "\n".join(self._run({'model': 'esm2_t6_8M_UR50D'}))
        assert 'esm2_t6_8M_UR50D' in cmds

    @pytest.mark.parametrize("model,python", [
        ("esmc_300m", "/opt/esmc-venv/bin/python"),
        ("esm3_sm_open_v1", "/opt/esmc-venv/bin/python"),
        ("esm2_t6_8M_UR50D", "embeddings python")])
    def test_model_runs_with_the_python_that_can_load_it(self, model, python):
        cmds = "\n".join(self._run({'model': model}))
        assert f"{python} /app/generate_embeddings.py" in cmds

    def test_pipeline_default_model_exists(self):
        from beak.remote.embeddings import ESMEmbeddings
        from beak.remote.pipeline import Pipeline
        p = Pipeline.__new__(Pipeline)
        p.steps = []
        p.embeddings()
        assert p.steps[0].params['model'] in ESMEmbeddings.AVAILABLE_MODELS

    def test_include_mean_is_default(self):
        cmds = "\n".join(self._run({}))
        assert '--include-mean' in cmds

    def test_include_per_tok_off_by_default(self):
        cmds = "\n".join(self._run({}))
        assert '--include-per-tok' not in cmds

    def test_include_per_tok_can_be_enabled(self):
        cmds = "\n".join(self._run({'include_per_tok': True}))
        assert '--include-per-tok' in cmds
