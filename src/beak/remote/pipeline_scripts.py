"""Bash-script generators for each pipeline step type.

Pure string builders — no SSH, no state. The `Pipeline` class in
`pipeline.py` dispatches to these by step_type.
"""

from typing import List


def _input_path(input_file: str, remote_path: str) -> str:
    """Path a step reads: absolute, a shell variable, or in the job folder."""
    if input_file.startswith(('/', '$')):
        return input_file
    return f"{remote_path}/{input_file}"


def generate_search_commands(step, step_dir, input_file, output_name, remote_path,
                             db_base_path) -> List[str]:
    """Generate MMseqs2 search commands."""
    from .search import MMseqsSearch, hits_fasta_commands

    database = step.params.get('database', 'uniref90')

    if database in MMseqsSearch.AVAILABLE_DBS:
        db_file = MMseqsSearch.AVAILABLE_DBS[database]
        db_path = f"{db_base_path}/{db_file}"
    elif database.startswith('/'):
        db_path = database
    else:
        db_path = f"{db_base_path}/{database}"

    # Handle preset - expand to actual parameters
    params_to_use = step.params.copy()

    if 'preset' in params_to_use:
        preset_name = params_to_use.pop('preset')
        if preset_name in MMseqsSearch.PRESETS:
            preset_params = MMseqsSearch.PRESETS[preset_name]['params'].copy()
            for k, v in preset_params.items():
                if k not in params_to_use:
                    params_to_use[k] = v

    param_str = []
    for k, v in params_to_use.items():
        if k == 'database':
            continue
        param_name = k.replace("_", "-")
        prefix = "-" if len(k) == 1 else "--"
        param_str.append(f'{prefix}{param_name} {v}')
    param_str = ' '.join(param_str)

    return [
        "# Create query database",
        f"mmseqs createdb {_input_path(input_file, remote_path)} {step_dir}/queryDB --dbtype 1",
        "",
        "# Run MMseqs2 search",
        f"mmseqs search \\",
        f"  {step_dir}/queryDB \\",
        f"  {db_path} \\",
        f"  {step_dir}/resultDB \\",
        f"  {step_dir}/tmp \\",
        f"  {param_str}",
        "",
        "# Convert to m8 format",
        f"mmseqs convertalis \\",
        f"  {step_dir}/queryDB \\",
        f"  {db_path} \\",
        f"  {step_dir}/resultDB \\",
        f"  {step_dir}/results.m8",
        "",
        "# Extract hit sequences",
        *hits_fasta_commands(db_path, f"{step_dir}/resultDB",
                             f"{step_dir}/seqDB", f"{step_dir}/{output_name}.fasta"),
        "",
        "# Count hits",
        f"CONTEXT[hit_count]=$(grep -c '^>' {step_dir}/{output_name}.fasta || true)",
        f"echo \"Found ${{CONTEXT[hit_count]}} hits\"",
        "",
        "# Cleanup",
        f"rm -rf {step_dir}/tmp {step_dir}/queryDB* {step_dir}/resultDB* {step_dir}/seqDB*"
    ]


# Runs on the server, so it uses only the standard library.
_FILTER_SCRIPT = '''
import re
import sys


def read_fasta(path):
    header, seq = None, []
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(seq)
                header, seq = line[1:], []
            elif header is not None:
                seq.append(line.replace(" ", ""))
    if header is not None:
        yield header, "".join(seq)


records = list(read_fasta(sys.argv[1]))
total = len(records)

if PARAMS["size"]:
    shortest, longest = PARAMS["size"]
    records = [r for r in records if shortest <= len(r[1]) <= longest]
if PARAMS["motif"]:
    records = [r for r in records if re.search(PARAMS["motif"], r[1])]
if PARAMS["remove_fragments"]:
    # Drop sequences that are more than 10% gaps or unknown residues.
    records = [r for r in records
               if r[1] and (r[1].count("-") + r[1].count("X")) / len(r[1]) <= 0.1]
if PARAMS["deduplicate"]:
    first = {}
    for header, seq in records:
        first.setdefault(seq, header)
    records = [(header, seq) for seq, header in first.items()]
if PARAMS["max_sequences"]:
    records.sort(key=lambda r: len(r[1]), reverse=True)
    records = records[:PARAMS["max_sequences"]]

with open(OUTPUT, "w", encoding="utf-8") as out:
    for header, seq in records:
        out.write(">" + header + "\\n")
        for i in range(0, len(seq), 60):
            out.write(seq[i:i + 60] + "\\n")
print(f"Filtered {total} sequences to {len(records)}")
'''


def generate_filter_commands(step, step_dir, input_file, remote_path) -> List[str]:
    """Generate commands that filter a FASTA file."""
    input_fasta = _input_path(input_file, remote_path)
    params = {key: step.params.get(key) for key in (
        'size', 'motif', 'remove_fragments', 'deduplicate', 'max_sequences')}
    script = (f"OUTPUT = {f'{step_dir}/filtered.fasta'!r}\n"
              f"PARAMS = {params!r}\n{_FILTER_SCRIPT}")

    return [
        f"cat > {step_dir}/filter.py << 'EOF'\n{script}EOF",
        f"python3 {step_dir}/filter.py {input_fasta}",
        f"CONTEXT[filtered_count]=$(grep -c '^>' {step_dir}/filtered.fasta || true)"
    ]


def generate_taxonomy_commands(step, step_dir, input_file, remote_path,
                               db_base_path) -> List[str]:
    """Generate MMseqs2 taxonomy commands."""
    from .taxonomy import MMseqsTaxonomy

    database = step.params.get('database') or 'uniprotkb'
    db_path = (f"{db_base_path}/{MMseqsTaxonomy.AVAILABLE_DBS[database]}"
            if database in MMseqsTaxonomy.AVAILABLE_DBS
            else database if database.startswith('/')
            else f"{db_base_path}/{database}")

    params = ['--tax-lineage 1'] if step.params.get('tax_lineage', True) else []
    params.extend(f"{'--' if len(k) > 1 else '-'}{k.replace('_', '-')} {v}"
                for k, v in step.params.items() if k not in ['database', 'tax_lineage'])

    input_fasta = _input_path(input_file, remote_path)

    return [
        f"mmseqs createdb {input_fasta} {step_dir}/queryDB",
        f"mmseqs taxonomy {step_dir}/queryDB {db_path} {step_dir}/taxResult {step_dir}/tmp {' '.join(params)}",
        f"mmseqs createtsv {step_dir}/queryDB {step_dir}/taxResult {step_dir}/taxonomy.tsv",
        f"rm -rf {step_dir}/tmp {step_dir}/queryDB* {step_dir}/taxResult*"
    ]


def generate_align_commands(step, step_dir, input_file, remote_path) -> List[str]:
    """Generate alignment commands for clustalo, mafft, or muscle."""
    from .align import _CMD_BUILDERS, ALGORITHMS

    params = dict(step.params)  # a copy: the job record keeps the original
    algorithm = params.pop('algorithm', 'clustalo')
    output_format = params.pop('output_format', 'fasta')

    algo_info = ALGORITHMS.get(algorithm, ALGORITHMS['clustalo'])
    log_path = f"{step_dir}/{algo_info['log_file']}"
    output_path = f"{step_dir}/alignment.{output_format}"
    filtered = f"{step_dir}/filtered_input.fasta"

    input_fasta = _input_path(input_file, remote_path)

    align_cmd = _CMD_BUILDERS[algorithm](
        filtered, output_path, output_format, log_path, params
    )

    return [
        "# Filter empty sequences",
        f"if command -v seqkit &> /dev/null; then",
        f"  seqkit seq -m 1 {input_fasta} > {filtered}",
        f"else",
        f"  awk '/^>/ {{if (seq) print header \"\\n\" seq; header=$0; seq=\"\"; next}} {{seq=seq $0}} END {{if (seq) print header \"\\n\" seq}}' {input_fasta} | \\",
        f"    awk 'BEGIN {{RS=\">\"; ORS=\"\"}} NR>1 {{split($0,a,\"\\n\"); seq=\"\"; for(i=2;i<=length(a);i++) seq=seq a[i]; if (length(seq)>0) print \">\" $0}}' > {filtered}",
        f"fi",
        "",
        f"echo \"Sequences for alignment: $(grep -c '^>' {filtered} || echo 0)\"",
        "",
        f"# Run {algo_info['name']}",
        align_cmd
    ]


def generate_tree_commands(step, step_dir, input_file, remote_path) -> List[str]:
    """Generate IQ-TREE commands with a safe fallback output."""
    input_alignment = _input_path(input_file, remote_path)

    params = []
    for key, value in step.params.items():
        param_name = key.replace("_", "-")
        prefix = "-" if len(key) == 1 else "--"
        params.append(f"{prefix}{param_name} {value}")

    return [
        f"if command -v iqtree2 &> /dev/null; then",
        f"  iqtree2 -s {input_alignment} -pre {step_dir}/tree {' '.join(params)}",
        f"elif command -v iqtree &> /dev/null; then",
        f"  iqtree -s {input_alignment} -pre {step_dir}/tree {' '.join(params)}",
        f"else",
        f"  echo '(iqtree not available)' > {step_dir}/tree.nwk",
        f"fi",
        f"if [ -f {step_dir}/tree.treefile ]; then cp {step_dir}/tree.treefile {step_dir}/tree.nwk; fi"
    ]


def generate_embeddings_commands(step, step_dir, input_file, remote_path,
                                 remote_job_dir,
                                 docker_dir=None,
                                 project_name='beak') -> List[str]:
    """Generate embedding commands using Docker service.

    docker_dir defaults to `{remote_job_dir}/docker` for backwards
    compatibility; pass an absolute path (e.g. from Pipeline._resolve_docker_dir)
    to target a shared service. project_name is threaded through so the
    docker compose invocation scopes to the same project that deployed the
    service.
    """
    from .embeddings import container_python

    if docker_dir is None:
        docker_dir = f"{remote_job_dir}/docker"

    model = step.params.get('model', 'esm2_t33_650M_UR50D')
    input_fasta = _input_path(input_file, remote_path)
    repr_layers = step.params.get('repr_layers', [-1])
    repr_layers_str = ' '.join(str(layer) for layer in repr_layers)
    embedding_flags = []
    if step.params.get('include_mean', True):
        embedding_flags.append('--include-mean')
    if step.params.get('include_per_tok', False):
        embedding_flags.append('--include-per-tok')
    flags_str = ' '.join(embedding_flags)
    gpu_id = int(step.params.get('gpu_id', 0))

    in_container = f"docker compose --project-name {project_name} exec -T embeddings"
    return [
        "# Generate embeddings using Docker service",
        f"cd {docker_dir}",
        f"mkdir -p {step_dir}/embeddings",
        "EMBED_EXIT=0",
        f"{in_container} "
        f"{container_python(model)} /app/generate_embeddings.py "
        f"--input {input_fasta} "
        f"--output {step_dir}/embeddings "
        f"--model {model} "
        f"--repr-layers {repr_layers_str} "
        f"{flags_str} "
        f"--gpu {gpu_id} || EMBED_EXIT=$?",
        "# The container runs as root; hand its files over even after a failure",
        f'{in_container} chown -hR "$(id -u):$(id -g)" {step_dir}/embeddings || true',
        '[ "$EMBED_EXIT" -eq 0 ]',
    ]
