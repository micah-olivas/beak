"""Tests for pulling tool invocations out of a generated job script.

Every remote manager builds a bash script, uploads it as `run.sh`, and
launches it with nohup. That script is the ground truth for what ran,
and it lives in the remote job dir that scratch cleanup deletes — so
the commands are extracted at submit time and stored in the job record
for `history.toml` to lift.

The script bodies below are trimmed copies of the real ones in
remote/search.py, remote/taxonomy.py, remote/align.py and
remote/embeddings.py, keeping the shapes that make extraction hard:
backslash continuations, `| tee` logging, `|| echo` fallbacks, awk
pre-filters, and a readiness loop that calls the same binary as the
real work.
"""

from beak.remote.base import RemoteJobManager, extract_commands

TOOLS = RemoteJobManager.VERSION_PROBES.keys()

SEARCH_SCRIPT = """#!/bin/bash
set -e

# Job metadata
echo "Job started: $(date)" > /j/status.txt
echo 'RUNNING' >> /j/status.txt

# Create query database
mmseqs createdb /j/query.fasta /j/queryDB --dbtype 1

# Run MMseqs2 search
mmseqs search \\
  /j/queryDB \\
  /srv/db/UniProtKB \\
  /j/resultDB \\
  /j/tmp \\
  -s 8.5 -e 10 --max-seqs 100000 \\
  2>&1 | tee /j/mmseqs.log

mmseqs convertalis \\
  /j/queryDB \\
  /srv/db/UniProtKB \\
  /j/resultDB \\
  /j/hits_taxonomy.tsv \\
  --format-output "target,taxid,taxname,taxlineage" \\
  >> /j/mmseqs.log 2>&1 \\
  || echo "(target DB has no taxonomy; skipping)" >> /j/mmseqs.log

if [ $? -eq 0 ]; then
    echo "COMPLETED" >> /j/status.txt
fi

rm -rf /j/tmp
"""

EMBEDDINGS_SCRIPT = """#!/bin/bash
set -eo pipefail
mkdir -p /j/embeddings
cd /docker
for attempt in $(seq 1 30); do
    if docker compose --project-name beak exec -T embeddings true 2>/dev/null; then
        READY=true
        break
    fi
    sleep 2
done
set +e
docker compose --project-name beak exec -T embeddings python \\
  /app/generate_embeddings.py \\
  --input /j/input.fasta \\
  --model esm2_t33_650M_UR50D \\
  --repr-layers 33 \\
  --gpu 0 \\
  2>&1 | tee /j/esm.log
EXIT_CODE=${PIPESTATUS[0]}
"""

ALIGN_SCRIPT = """#!/bin/bash
set -e
awk '/^>/ {if (seq) print header "\\n" seq}' /j/in.fasta > /j/filtered.fasta
SEQ_COUNT=$(grep -c '^>' /j/filtered.fasta || echo 0)
clustalo -i /j/filtered.fasta -o /j/alignment.fasta --outfmt=fa --threads=8 \\
  --force 2>&1 | tee -a /j/align.log
"""


def test_joins_continuations_into_one_command():
    """A multi-line mmseqs call is one logical command, not six."""
    commands = extract_commands(SEARCH_SCRIPT, TOOLS)
    search = [c for c in commands if c.startswith("mmseqs search")]
    assert len(search) == 1
    assert search[0] == (
        "mmseqs search /j/queryDB /srv/db/UniProtKB /j/resultDB /j/tmp "
        "-s 8.5 -e 10 --max-seqs 100000"
    )


def test_strips_logging_and_fallbacks_but_keeps_real_arguments():
    """`| tee`, redirections and `|| echo` say nothing about the result."""
    commands = extract_commands(SEARCH_SCRIPT, TOOLS)
    tax = [c for c in commands if "hits_taxonomy" in c][0]
    assert "tee" not in tax
    assert "2>&1" not in tax
    assert ">>" not in tax
    assert "||" not in tax
    assert "echo" not in tax
    # The format spec is a real argument and must survive.
    assert '--format-output "target,taxid,taxname,taxlineage"' in tax


def test_excludes_shell_scaffolding():
    """Status echoes, mkdir, cd and scratch removal are not the analysis."""
    commands = extract_commands(SEARCH_SCRIPT, TOOLS)
    assert [c.split()[0] for c in commands] == ["mmseqs", "mmseqs", "mmseqs"]
    joined = " ".join(commands)
    for noise in ("echo", "rm -rf", "status.txt", "set -e"):
        assert noise not in joined


def test_excludes_a_readiness_probe_that_calls_the_same_binary():
    """`if docker compose … true` warms the container; it isn't the work.

    The allowlist checks the *first* token, so a probe nested in an
    `if` is skipped while the bare invocation is kept.
    """
    commands = extract_commands(EMBEDDINGS_SCRIPT, TOOLS)
    assert len(commands) == 1
    assert "generate_embeddings.py" in commands[0]
    assert "exec -T embeddings true" not in commands[0]
    assert "--model esm2_t33_650M_UR50D" in commands[0]
    assert "--gpu 0" in commands[0]


def test_excludes_the_awk_prefilter_and_keeps_the_aligner():
    commands = extract_commands(ALIGN_SCRIPT, TOOLS)
    assert commands == [
        "clustalo -i /j/filtered.fasta -o /j/alignment.fasta "
        "--outfmt=fa --threads=8 --force"
    ]


def test_unknown_tool_yields_nothing_rather_than_shell_noise():
    """An allowlist fails closed: no false commands from a new tool."""
    script = "#!/bin/bash\nset -e\nsomenewtool --in a --out b\necho done\n"
    assert extract_commands(script, TOOLS) == []


def test_empty_inputs_are_handled():
    assert extract_commands("", TOOLS) == []
    assert extract_commands(None, TOOLS) == []
    assert extract_commands(SEARCH_SCRIPT, []) == []


def test_allowlist_is_the_version_probe_table():
    """Reusing VERSION_PROBES keeps the two lists from drifting.

    If a tool gains a version probe it becomes extractable for free;
    if it never had one, `beak doctor` wouldn't know about it either.
    """
    for tool in ("mmseqs", "clustalo", "mafft", "muscle", "docker", "hmmscan"):
        assert tool in RemoteJobManager.VERSION_PROBES


def test_provenance_fields_never_raise_on_a_bad_script():
    """Recording how a job was launched must not be able to fail the launch."""
    mgr = RemoteJobManager.__new__(RemoteJobManager)  # no SSH connection
    fields = mgr._provenance_fields(None)
    assert "commands" not in fields
    # The invocation is independent of the script and should still land.
    assert fields["invocation"]

    fields = mgr._provenance_fields(SEARCH_SCRIPT)
    assert len(fields["commands"]) == 3
