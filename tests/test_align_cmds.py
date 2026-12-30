"""Unit tests for remote/align.py command builders — pure string builders."""

import os
import subprocess

import pytest

from beak.remote.align import (
    ALGORITHMS,
    _CMD_BUILDERS,
    _build_clustalo_cmd,
    _build_mafft_cmd,
    _build_muscle_cmd,
)


IN = '/in/seqs.fasta'
OUT = '/out/aln.fasta'
LOG = '/out/tool.log'


class TestAlgorithmsTable:
    def test_registered_algorithms(self):
        assert set(ALGORITHMS) == {'clustalo', 'mafft', 'muscle'}

    def test_each_has_log_file_and_default_format(self):
        for name, info in ALGORITHMS.items():
            assert 'log_file' in info
            assert info['default_format'] in info['output_formats']

    def test_builders_cover_all_algorithms(self):
        assert set(_CMD_BUILDERS) == set(ALGORITHMS)


class TestClustaloCmd:
    def test_basic_invocation(self):
        cmd = _build_clustalo_cmd(IN, OUT, 'fasta', LOG, {})
        assert 'clustalo' in cmd
        assert f'-i {IN}' in cmd
        assert f'-o {OUT}' in cmd
        assert LOG in cmd

    def test_default_fasta_suppresses_outfmt_flag(self):
        cmd = _build_clustalo_cmd(IN, OUT, 'fasta', LOG, {})
        assert '--outfmt' not in cmd

    def test_non_fasta_format_adds_outfmt_flag(self):
        cmd = _build_clustalo_cmd(IN, OUT, 'phylip', LOG, {})
        assert '--outfmt=phylip' in cmd

    def test_params_get_long_flags_with_dashes(self):
        cmd = _build_clustalo_cmd(IN, OUT, 'fasta', LOG, {'max_iterations': 3})
        assert '--max-iterations=3' in cmd


class TestMafftCmd:
    def test_basic_invocation_writes_stdout_to_output(self):
        cmd = _build_mafft_cmd(IN, OUT, 'fasta', LOG, {})
        assert cmd.startswith('mafft')
        assert f'> {OUT}' in cmd
        assert f'2> {LOG}' in cmd
        assert IN in cmd

    def test_boolean_true_becomes_bare_flag(self):
        cmd = _build_mafft_cmd(IN, OUT, 'fasta', LOG, {'auto': True})
        assert '--auto' in cmd
        assert '--auto True' not in cmd  # boolean must not get a value

    def test_valued_param_gets_space_separated_value(self):
        cmd = _build_mafft_cmd(IN, OUT, 'fasta', LOG, {'thread': 8})
        assert '--thread 8' in cmd

    def test_underscore_to_dash_conversion(self):
        cmd = _build_mafft_cmd(IN, OUT, 'fasta', LOG, {'op_penalty': 1.5})
        assert '--op-penalty 1.5' in cmd


class TestMuscleCmd:
    # Each version rejects the other's options, as the real programs do.
    FAKE = """#!/bin/bash
[ "$1" = "-version" ] && { echo "BANNER"; exit 0; }
while [ $# -gt 0 ]; do
  case "$1" in
    IN_FLAG) input=$2; shift ;;
    OUT_FLAG) output=$2; shift ;;
    -maxiters) shift ;;
    -verbose) [ "IN_FLAG" = "-align" ] || exit 1 ;;
    *) echo "Invalid command line option $1" >&2; exit 1 ;;
  esac
  shift
done
echo aligning; cp "$input" "$output"
"""

    @pytest.mark.parametrize("banner,in_flag,out_flag", [
        ("MUSCLE v3.8.1551 by Robert C. Edgar", "-in", "-out"),
        ("muscle 5.1.linux64 []", "-align", "-output")])
    def test_runs_with_either_version(self, tmp_path, banner, in_flag, out_flag):
        fake = tmp_path / "muscle"
        fake.write_text(self.FAKE.replace("BANNER", banner)
                        .replace("IN_FLAG", in_flag).replace("OUT_FLAG", out_flag))
        fake.chmod(0o755)
        (tmp_path / "in.fasta").write_text(">a\nMK\n")

        def run(**params):
            cmd = _build_muscle_cmd(
                tmp_path / "in.fasta", tmp_path / "out.fasta", "fasta",
                tmp_path / "log", params)
            return subprocess.run(
                ["bash", "-c", "set -eo pipefail\n" + cmd], capture_output=True,
                env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"})

        assert run(maxiters=2).returncode == 0
        assert (tmp_path / "out.fasta").read_text() == ">a\nMK\n"
        assert "aligning" in (tmp_path / "log").read_text()
        # A failure still has to get past `| tee`.
        assert run(nonsense=1).returncode != 0

    def test_basic_invocation(self):
        cmd = _build_muscle_cmd(IN, OUT, 'fasta', LOG, {})
        assert 'muscle' in cmd
        assert f'-align {IN}' in cmd
        assert f'-output {OUT}' in cmd
        assert LOG in cmd

    def test_param_becomes_single_dash_flag_with_value(self):
        cmd = _build_muscle_cmd(IN, OUT, 'fasta', LOG, {'super5': True})
        assert '-super5 True' in cmd
