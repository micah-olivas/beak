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


def _pairs(ctx, param, items):
    """Parse repeated KEY=VALUE options into a dict."""
    pairs = {}
    for item in items:
        key, sep, value = item.partition('=')
        if not (sep and key.strip() and value.strip()):
            raise click.BadParameter(f"'{item}' should look like KEY=VALUE")
        pairs[key.strip()] = value.strip()
    return pairs


@project.command('import')
@click.argument('project_name', metavar='PROJECT')
@click.argument('csv_file', type=click.Path(exists=True, dir_okay=False))
@click.option('--values', required=True,
              help='Columns holding measurements, separated by commas.')
@click.option('--experiment', default=None,
              help='Experiment name (default: the file name).')
@click.option('--unit', 'units', multiple=True, callback=_pairs, metavar='COLUMN=UNIT',
              help='Unit of a measurement column. Repeatable.')
@click.option('--condition', 'conditions', multiple=True, callback=_pairs,
              metavar='KEY=VALUE',
              help='Condition shared by the whole experiment. Repeatable.')
@click.option('--column', 'columns', multiple=True, callback=_pairs, metavar='ROLE=COLUMN',
              help='Name a column that isn\'t detected. Roles: mutation, position, '
                   'sequence, accession, parent, name, replicate. Repeatable.')
@click.option('--construct', default='', help='Tag or construct used, e.g. "N-terminal His6".')
@click.option('--notes', default='', help='Free-text notes.')
@click.option('--offset', type=int, default=0,
              help='Added to positions in the file to match the parent sequence.')
@click.option('--dry-run', is_flag=True, help='Check the file without importing it.')
@click.option('--json', 'json_local', is_flag=True,
              help='Emit the import summary as a JSON object on stdout.')
@click.pass_context
def project_import(ctx, project_name, csv_file, values, experiment, units, conditions,
                   columns, construct, notes, offset, dry_run, json_local):
    """Import measurements from a CSV file.

    Each row describes a protein by its mutations (A123G or A123G/L45F), full
    sequence, or UniProt accession. An experiment with the same name is
    replaced.
    """
    import re
    from pathlib import Path
    from ..project import BeakProject, BeakProjectError
    from ..project.experiments import COLUMN_NAMES
    from .theme import get_console
    from ._common import json_mode, emit_json

    bad = sorted(set(columns) - set(COLUMN_NAMES))
    if bad:
        raise click.BadParameter(f"unknown role '{bad[0]}'. Use one of: "
                                 f"{', '.join(COLUMN_NAMES)}", param_hint='--column')
    if experiment is None:
        experiment = re.sub(r'[^A-Za-z0-9_-]+', '_', Path(csv_file).stem).strip('_')
    try:
        summary = BeakProject.load(project_name).import_experiment(
            csv_file, experiment, [v.strip() for v in values.split(',') if v.strip()],
            columns=columns, units=units, conditions=conditions, construct=construct,
            notes=notes, offset=offset, dry_run=dry_run)
    except BeakProjectError as e:
        raise click.ClickException(str(e))

    if json_mode(ctx, json_local):
        emit_json(summary)
        return

    console = get_console()
    verb = ('Would import' if dry_run else
            'Replaced' if summary['replaced'] else 'Imported')
    console.print(f"\n[brand]{verb} '{experiment}'[/brand]")
    console.print(f"  Measurements  {summary['n_measurements']:,}")
    console.print(f"  Sequences     {summary['n_sequences']:,} "
                  f"({summary['n_new_sequences']:,} new to this project)")
    for kind, n in summary['kinds'].items():
        console.print(f"    {kind:14s}{n:,}")
    if summary['errors']:
        console.print(f"  Error columns {', '.join(summary['errors'].values())}", markup=False)
    if summary['context_columns']:
        console.print(f"  Also kept     {', '.join(summary['context_columns'])}", markup=False)
    if summary['rows_skipped']:
        console.print(f"  Skipped       {summary['rows_skipped']:,} rows with no values")
    console.print()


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
