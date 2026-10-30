"""`beak project` commands."""

from datetime import datetime

import click

from .main import main


@main.group()
def project():
    """Manage beak projects (~/.beak/projects/<name>/)"""
    pass


@project.command('init')
@click.argument('name')
@click.option('--uniprot', 'uniprot_id', default=None,
              help='UniProt accession (e.g., P00533) — fetches sequence + metadata.')
@click.option('--sequence', 'sequence_file', default=None,
              type=click.Path(exists=True, dir_okay=False),
              help='Local FASTA file with the target sequence.')
@click.option('--description', default="", help='One-line project description.')
@click.option('--json', 'json_local', is_flag=True,
              help='Emit the created project as a JSON object on stdout.')
@click.pass_context
def project_init(ctx, name, uniprot_id, sequence_file, description, json_local):
    """Create a new project with a target sequence."""
    from ..project import BeakProject, BeakProjectError
    from .theme import get_console
    from ._common import json_mode, emit_json

    try:
        proj = BeakProject.init(
            name=name,
            uniprot_id=uniprot_id,
            sequence_file=sequence_file,
            description=description,
        )
    except BeakProjectError as e:
        raise click.ClickException(str(e))

    target = proj.manifest().get('target', {})

    if json_mode(ctx, json_local):
        emit_json({
            'name': proj.name,
            'path': str(proj.path),
            'target': {k: target.get(k) for k in
                       ('uniprot_id', 'gene_name', 'organism', 'length')},
        })
        return

    console = get_console()
    console.print(f"\n[brand]Created project '{proj.name}'[/brand]")
    console.print(f"[dim]{proj.path}[/dim]\n")
    for label, key in (('Target', 'uniprot_id'), ('Gene', 'gene_name'),
                       ('Organism', 'organism')):
        if target.get(key):
            console.print(f"  {label:9s} {target[key]}")
    console.print(f"  {'Length':9s} {target.get('length', '?')} aa\n")


@project.command('list')
@click.option('--json', 'json_local', is_flag=True,
              help='Emit the project list as a JSON array on stdout.')
@click.pass_context
def project_list(ctx, json_local):
    """List all known projects."""
    from rich.table import Table
    from ..project import BeakProject, PROJECTS_DIR
    from .theme import get_console, BEAK_BLUE
    from ._common import json_mode, emit_json

    projects = BeakProject.list_projects()

    if json_mode(ctx, json_local):
        emit_json([_project_summary(p) for p in projects])
        return

    console = get_console()

    if not projects:
        console.print(f"\n[dim]No projects yet under {PROJECTS_DIR}.[/dim]")
        console.print("[dim]Create one with: beak project init <name> --uniprot <id>[/dim]\n")
        return

    status_colors = {
        'ready': 'green', 'running': 'yellow', 'submitted': 'cyan',
        'queued': 'cyan', 'completed': 'green', 'failed': 'red',
        'cancelled': 'dim', 'new': 'dim',
    }

    table = Table(title="Projects", border_style=BEAK_BLUE)
    table.add_column("Name", style="bold")
    table.add_column("Target", style="dim")
    table.add_column("Length", justify="right")
    table.add_column("Size", justify="right")
    table.add_column("Status")
    table.add_column("Created", style="dim")

    for proj in projects:
        m = proj.manifest()
        target = m.get('target', {})
        proj_meta = m.get('project', {})
        target_id = target.get('uniprot_id') or target.get('uniprot_name') or '-'
        length = target.get('length')
        length_str = f"{length:,}" if length else '-'
        size_str = _human_size(proj.cached_size())
        status = proj.status_summary()
        status_str = f"[{status_colors.get(status, 'dim')}]{status}[/{status_colors.get(status, 'dim')}]"
        created_str = _format_dt(proj_meta.get('created_at'))
        table.add_row(proj.name, target_id, length_str, size_str, status_str, created_str)

    console.print()
    console.print(table)
    console.print()


@project.command('status')
@click.argument('name')
@click.option('--json', 'json_local', is_flag=True,
              help='Emit the project status as a JSON object on stdout.')
@click.pass_context
def project_status(ctx, name, json_local):
    """Show layer state and disk usage for a project."""
    from rich.table import Table
    from ..project import BeakProject, BeakProjectError
    from .theme import get_console, BEAK_BLUE, STAGE_ICONS
    from ._common import json_mode, emit_json

    try:
        proj = BeakProject.load(name)
    except BeakProjectError as e:
        raise click.ClickException(str(e))

    m = proj.manifest()
    target = m.get('target', {})
    proj_meta = m.get('project', {})

    _LAYERS = ('target', 'homologs', 'domains', 'structures', 'experiments')

    if json_mode(ctx, json_local):
        sizes = proj.disk_usage_by_layer()
        emit_json({
            'name': proj.name,
            'path': str(proj.path),
            'description': proj_meta.get('description') or None,
            'target': {k: target.get(k) for k in
                       ('uniprot_id', 'gene_name', 'organism', 'length')},
            'layers': {
                layer: {'present': bool(m.get(layer)),
                        'size_bytes': sizes.get(layer, 0)}
                for layer in _LAYERS
            },
            'status': proj.status_summary(),
            'total_size_bytes': proj.disk_usage(),
        })
        return

    console = get_console()
    console.print(f"\n[brand]Project: {proj.name}[/brand]")
    console.print(f"[dim]{proj.path}[/dim]")
    if proj_meta.get('description'):
        console.print(f"[dim]{proj_meta['description']}[/dim]")
    console.print()

    if target:
        console.print("[bold]Target[/bold]")
        for key in ('uniprot_id', 'gene_name', 'organism', 'length'):
            val = target.get(key)
            if val is not None:
                console.print(f"  {key:12s} {val}")
        console.print()

    sizes = proj.disk_usage_by_layer()

    layers_table = Table(title="Layers", border_style=BEAK_BLUE)
    layers_table.add_column("Layer", style="bold")
    layers_table.add_column("Status")
    layers_table.add_column("Size", justify="right")

    for layer in _LAYERS:
        present = bool(m.get(layer))
        icon = STAGE_ICONS['done'] if present else STAGE_ICONS['pending']
        size = sizes.get(layer, 0)
        size_str = _human_size(size) if size else '[dim]--[/dim]'
        layers_table.add_row(layer, icon, size_str)

    console.print(layers_table)
    console.print(f"\n[dim]Total on disk: {_human_size(proj.disk_usage())}[/dim]\n")


@project.command('history')
@click.argument('name')
@click.option('--set', 'set_name', default=None,
              help='Only runs against this homolog set.')
@click.option('--action', default=None,
              help='Only runs with this action (e.g. homologs.search). '
                   'A trailing dot matches a prefix: --action homologs.')
@click.option('-n', '--limit', default=0, type=int,
              help='Show only the last N runs (default: all).')
@click.option('--full', is_flag=True,
              help='Expand every parameter, command, and file instead of a '
                   'one-line summary.')
@click.option('--check', is_flag=True,
              help="Re-hash each run's outputs and report whether the files "
                   'on disk are still the ones it produced.')
@click.option('--json', 'json_local', is_flag=True,
              help='Emit the runs as a JSON array on stdout.')
@click.pass_context
def project_history(ctx, name, set_name, action, limit, full, check, json_local):
    """Show what was run against a project, and with what settings.

    Reads `history.toml`, the append-only record written alongside the
    manifest. Unlike the manifest's `job_id` pointers, these entries
    survive remote scratch cleanup, so the parameters, commands, and
    file hashes that produced an artefact stay readable after the job
    directory is gone.
    """
    from rich.table import Table
    from ..project import BeakProject, BeakProjectError
    from ..project.history import verify_outputs
    from .theme import get_console, BEAK_BLUE
    from ._common import json_mode, emit_json

    try:
        proj = BeakProject.load(name)
    except BeakProjectError as e:
        raise click.ClickException(str(e))

    runs = proj.runs()
    if set_name:
        runs = [r for r in runs if r.get('set') == set_name]
    if action:
        runs = ([r for r in runs if str(r.get('action', '')).startswith(action)]
                if action.endswith('.')
                else [r for r in runs if r.get('action') == action])
    if limit and limit > 0:
        runs = runs[-limit:]

    if check:
        # Verify against the unfiltered history: whether a path was
        # later rewritten is a fact about the whole record, and a --set
        # or --action filter would hide the run that superseded it.
        rows = verify_outputs(proj.path)
        shown = {r.get('id') for r in runs}
        rows = [row for row in rows if row['run'] in shown]
        _report_check(ctx, proj, rows, json_local)
        return

    if json_mode(ctx, json_local):
        emit_json([_jsonable(r) for r in runs])
        return

    console = get_console()

    if not runs:
        console.print(f"\n[dim]No runs recorded for '{proj.name}'.[/dim]")
        if not proj.history_path.exists():
            # Projects created before history.toml existed have no
            # record and can't get one retroactively — say so rather
            # than implying nothing ever ran.
            console.print(
                "[dim]This project predates history tracking; runs are "
                "recorded from the next operation onward.[/dim]\n"
            )
        else:
            console.print("[dim]Try widening --set / --action.[/dim]\n")
        return

    console.print(f"\n[brand]History: {proj.name}[/brand]")
    console.print(f"[dim]{proj.history_path}[/dim]\n")

    if full:
        for run in runs:
            _print_run_detail(console, run)
        return

    # Six columns don't fit an 80-column terminal. Drop the tool
    # instead of letting Rich shave every column — the tool is always
    # in --full and in the file, whereas a truncated action or set
    # name leaves the row unidentifiable.
    show_tool = console.width >= 100

    rows = []
    for run in runs:
        tool = run.get('tool') or '-'
        if run.get('tool_version'):
            tool = f"{tool} {run['tool_version']}"
        cells = [
            str(run.get('id', '-')),
            _format_dt_short(run.get('finished_at')),
            str(run.get('action', '?')),
        ]
        if show_tool:
            cells.append(tool)
        cells.append(run.get('set') or '')
        rows.append((cells, run.get('status', 'completed'), run))

    # Rich shrinks *every* flexible column proportionally once the
    # table exceeds the terminal width, which turns "homologs.search"
    # into "homologs.s…" in every row. Size the settings digest to the
    # space actually left over instead, so the identifying columns are
    # never the ones that give.
    n_fixed = len(rows[0][0])
    fixed = [max(len(cells[i]) for cells, _, _ in rows) for i in range(n_fixed)]
    # 2 cells of padding per column, plus one border rule per column
    # boundary and the two outer edges.
    budget = console.width - sum(fixed) - (n_fixed + 1) * 2 - (n_fixed + 2)
    budget = max(16, min(budget, 80))

    table = Table(border_style=BEAK_BLUE)
    table.add_column("Run", style="dim", no_wrap=True)
    table.add_column("When", style="dim", no_wrap=True)
    table.add_column("Action", style="bold", no_wrap=True)
    if show_tool:
        table.add_column("Tool", no_wrap=True)
    table.add_column("Set", no_wrap=True)
    table.add_column("Settings", overflow="ellipsis", no_wrap=True)

    for cells, status, run in rows:
        cells = list(cells)
        if status != 'completed':
            cells[2] = f"[red]{cells[2]}[/red]"
        cells[-1] = cells[-1] or '[dim]--[/dim]'
        table.add_row(*cells, _summarize_params(run, budget) or '[dim]--[/dim]')

    console.print(table)
    console.print(f"\n[dim]{len(runs)} run(s). "
                  f"Use --full for complete parameters.[/dim]\n")


def _summarize_params(run: dict, width: int) -> str:
    """One-line `k=v` digest of a run's params, for the compact table.

    Truncated to `width`: a single absolute path would otherwise take
    the column over a dozen wrapped lines and bury the runs on either
    side. `--full` is the complete view.
    """
    params = run.get('params') or {}
    parts = []
    db = (run.get('database') or {}).get('name')
    if db:
        parts.append(f"db={db}")
    for key, value in params.items():
        text = str(value)
        if len(text) > 18:
            text = text[:17] + '…'
        parts.append(f"{key}={text}")

    summary = ' '.join(parts)
    return summary if len(summary) <= width else summary[:width - 1] + '…'


def _print_run_detail(console, run: dict) -> None:
    """Full expansion of one run, for `--full`."""
    from .theme import BEAK_BLUE

    header = f"{run.get('id', '?')}  {run.get('action', '?')}"
    console.print(f"[bold][{BEAK_BLUE}]{header}[/{BEAK_BLUE}][/bold]")

    for label, key in (('status', 'status'), ('set', 'set'),
                       ('model', 'model'), ('tool', 'tool'),
                       ('version', 'tool_version'), ('host', 'host'),
                       ('job', 'job_id'), ('beak', 'beak_version')):
        if run.get(key):
            console.print(f"  {label:10s} {run[key]}")
    for label, key in (('started', 'started_at'), ('finished', 'finished_at')):
        if run.get(key):
            console.print(f"  {label:10s} {_format_dt_full(run[key])}")

    for section in ('database', 'params'):
        values = run.get(section) or {}
        if values:
            console.print(f"  [bold]{section}[/bold]")
            for k, v in values.items():
                console.print(f"    {k:20s} {v}")

    if run.get('invocation'):
        console.print("  [bold]invoked as[/bold]")
        console.print(f"    {run['invocation']}",
                      overflow="ignore", crop=False)

    # Printed without wrapping so a copied line is runnable; long mmseqs
    # invocations are meant to be scrolled, not reflowed.
    if run.get('commands'):
        console.print("  [bold]commands[/bold]")
        for command in run['commands']:
            console.print(f"    {command}", overflow="ignore", crop=False)

    for section in ('inputs', 'outputs'):
        entries = run.get(section) or []
        if entries:
            console.print(f"  [bold]{section}[/bold]")
            for entry in entries:
                detail = []
                if entry.get('n_records') is not None:
                    detail.append(f"{entry['n_records']:,} records")
                if entry.get('bytes') is not None:
                    detail.append(_human_size(entry['bytes']))
                suffix = f"  [dim]({', '.join(detail)})[/dim]" if detail else ""
                console.print(f"    {entry.get('path', '?')}{suffix}")
                if entry.get('sha256'):
                    console.print(f"      [dim]sha256 {entry['sha256']}[/dim]")

    if run.get('note'):
        console.print(f"  [dim]{run['note']}[/dim]")
    console.print()


_CHECK_STYLES = {
    'ok': ('green', '='),
    'changed': ('red', '!'),
    'missing': ('yellow', '?'),
    'unhashed': ('dim', '-'),
    'superseded': ('dim', '~'),
}


def _report_check(ctx, proj, rows: list, json_local: bool) -> None:
    """Render `--check` results and set a scriptable exit code."""
    from rich.table import Table
    from .theme import get_console, BEAK_BLUE
    from ._common import json_mode, emit_json

    if json_mode(ctx, json_local):
        emit_json(rows)
    else:
        console = get_console()
        console.print(f"\n[brand]Checking outputs: {proj.name}[/brand]")
        console.print(f"[dim]{proj.history_path}[/dim]\n")

        if not rows:
            console.print("[dim]No recorded outputs to check.[/dim]\n")
            return

        table = Table(border_style=BEAK_BLUE)
        table.add_column("Run", style="dim", no_wrap=True)
        table.add_column("Action", style="bold", no_wrap=True)
        table.add_column("", no_wrap=True)
        table.add_column("Status", no_wrap=True)
        table.add_column("File", overflow="ellipsis", no_wrap=True)

        for row in rows:
            style, glyph = _CHECK_STYLES.get(row['status'], ('dim', ' '))
            table.add_row(
                str(row.get('run') or '-'),
                str(row.get('action') or '-'),
                f"[{style}]{glyph}[/{style}]",
                f"[{style}]{row['status']}[/{style}]",
                row['path'],
            )
        console.print(table)

        changed = [r for r in rows if r['status'] == 'changed']
        if changed:
            console.print(
                f"\n[red]{len(changed)} output(s) no longer match the run that "
                f"produced them.[/red]"
            )
        else:
            console.print("\n[dim]No output contradicts its recorded hash.[/dim]")
        console.print(
            "[dim]~ superseded: a later run rewrote the file, so the earlier "
            "hash is not what it should hold now.[/dim]\n"
        )

    # A changed output means an artefact was modified outside the run
    # that claims to have produced it — the one state a script should
    # branch on. Missing files are routine (sets get deleted), so they
    # are reported without failing the command.
    if any(r['status'] == 'changed' for r in rows):
        ctx.exit(1)


def _jsonable(run: dict) -> dict:
    """Datetimes -> ISO strings so a run survives `json.dumps`."""
    out = {}
    for k, v in run.items():
        if isinstance(v, datetime):
            out[k] = v.isoformat()
        else:
            out[k] = v
    return out


def _format_dt_short(value) -> str:
    """Date + time to the minute — runs on the same day are common."""
    if value is None:
        return '-'
    if isinstance(value, datetime):
        return value.strftime('%Y-%m-%d %H:%M')
    try:
        return datetime.fromisoformat(str(value)).strftime('%Y-%m-%d %H:%M')
    except (ValueError, TypeError):
        return str(value)


def _format_dt_full(value) -> str:
    if isinstance(value, datetime):
        return value.strftime('%Y-%m-%d %H:%M:%S')
    try:
        return datetime.fromisoformat(str(value)).strftime('%Y-%m-%d %H:%M:%S')
    except (ValueError, TypeError):
        return str(value)


def _project_summary(proj) -> dict:
    """One project's JSON summary for `project list --json`."""
    m = proj.manifest()
    target = m.get('target', {})
    proj_meta = m.get('project', {})
    created = proj_meta.get('created_at')
    if isinstance(created, datetime):
        created = created.isoformat()
    return {
        'name': proj.name,
        'path': str(proj.path),
        'target': target.get('uniprot_id') or target.get('uniprot_name'),
        'gene_name': target.get('gene_name'),
        'organism': target.get('organism'),
        'length': target.get('length'),
        'size_bytes': proj.cached_size(),
        'status': proj.status_summary(),
        'created_at': created,
    }


def _human_size(n: float) -> str:
    if n < 1024:
        return f"{int(n)} B"
    for unit in ('KB', 'MB', 'GB', 'TB'):
        n /= 1024.0
        if n < 1024:
            return f"{n:.1f} {unit}"
    return f"{n:.1f} PB"


def _format_dt(value) -> str:
    if value is None:
        return '-'
    if isinstance(value, datetime):
        return value.strftime('%Y-%m-%d')
    try:
        return datetime.fromisoformat(str(value)).strftime('%Y-%m-%d')
    except (ValueError, TypeError):
        return str(value)
