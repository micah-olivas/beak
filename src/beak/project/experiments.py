"""Import measurements from a CSV into a project.

Each unique sequence is stored once, in `library/sequences.parquet`. Each
experiment is a long table, `experiments/<name>/measurements.parquet`, with
one row per measured value that refers to a sequence by its ID. The original
CSV is kept beside it as `raw.csv`, and settings go in the manifest.

Nothing is written unless every row of the file can be read.
"""

import os
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import pandas as pd

from .sequences import (
    apply_mutations, differences, format_mutations, format_sequence,
    parse_mutations, parse_sequence, sequence_id,
)

LIBRARY_COLUMNS = ['sequence_id', 'sequence', 'names', 'kind', 'parent_id',
                   'mutations', 'accession']
MEASUREMENT_COLUMNS = ['sequence_id', 'property', 'value', 'limit', 'unit',
                       'error', 'error_type', 'replicate']

# Column names recognized without being told, compared in lower case.
COLUMN_NAMES = {
    'mutation': ('mutation', 'mutations', 'mutant', 'variant', 'mut', 'sub',
                 'substitution', 'perturbation'),
    'position': ('position', 'pos', 'site'),
    'sequence': ('sequence', 'seq'),
    'accession': ('accession', 'uniprot', 'uniprot_id'),
    'parent': ('parent',),
    'name': ('name',),
    'replicate': ('replicate', 'rep'),
}
ERROR_SUFFIXES = ('error', 'err', 'sd', 'std', 'se', 'sem')

_BLANK = {'', 'na', 'n/a', 'nan', 'none', 'null'}
_NOT_DETERMINED = {'nd', 'n.d.', 'n.d'}
_WILD_TYPE = {'wt', 'wildtype', 'wild type', 'wild-type'}
_LIMIT_RE = re.compile(r'([<>])=?\s*(.+)')
_ACCESSION_RE = re.compile(
    r'(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})')
_MAX_ERRORS_SHOWN = 10


def detect_columns(columns: Sequence[str]) -> Dict[str, str]:
    """Match a CSV's columns to roles such as 'mutation' or 'replicate'."""
    lower = {}
    for column in columns:
        lower.setdefault(str(column).strip().lower(), column)
    return {role: next(lower[n] for n in names if n in lower)
            for role, names in COLUMN_NAMES.items()
            if any(n in lower for n in names)}


def error_columns(columns: Sequence[str], values: Sequence[str]) -> Dict[str, tuple]:
    """Find error columns by name: `kcat_sd` holds the SD of `kcat`."""
    lower = {str(c).lower(): c for c in columns}
    return {value: (lower[f'{value.lower()}_{suffix}'], suffix)
            for value in values for suffix in reversed(ERROR_SUFFIXES)
            if f'{value.lower()}_{suffix}' in lower}


def parse_value(text: str):
    """Return (value, limit), or None for a blank cell.

    `<0.01` is (0.01, '<'). `n.d.` is (None, 'nd').
    """
    text = text.strip()
    if text.lower() in _BLANK:
        return None
    if text.lower() in _NOT_DETERMINED:
        return None, 'nd'
    match = _LIMIT_RE.fullmatch(text)
    limit, number = match.groups() if match else ('', text)
    try:
        value = float(number)
    except ValueError:
        value = float('nan')
    if value != value or value in (float('inf'), float('-inf')):
        raise ValueError(f"'{text}' isn't a number")
    return value, limit


def _uniprot_sequence(accession: str) -> str:
    from ..api.uniprot import fetch_uniprot
    path = Path(fetch_uniprot(accession))
    try:
        return _read_fasta(path)
    finally:
        shutil.rmtree(path.parent, ignore_errors=True)


def _read_fasta(path: Path) -> str:
    """First sequence in a FASTA file."""
    record = path.read_text().lstrip('>').split('\n>')[0]
    return ''.join(record.splitlines()[1:])


class Library:
    """The project's unique sequences, keyed by ID."""

    def __init__(self, rows: Sequence[dict], target: Sequence[str],
                 target_names: Sequence[str], accession: str,
                 fetch: Callable[[str], str]):
        self.rows = {row['sequence_id']: dict(row) for row in rows}
        self._names = {name.lower(): row['sequence_id'] for row in rows
                       for name in row['names'].split(';') if name}
        self._fetch = fetch
        self._accessions = {row['accession']: row['sequence_id']
                            for row in rows if row['accession']}
        self.target_id = self.add(target, kind='wild type', accession=accession)
        for name in target_names:
            self._names.setdefault(name.lower(), self.target_id)
        self._names['target'] = self.target_id

    def residues(self, seq_id: str) -> List[str]:
        return parse_sequence(self.rows[seq_id]['sequence'])

    def add(self, residues: Sequence[str], name: str = '', kind: str = 'other',
            parent_id: str = '', mutations: str = '', accession: str = '') -> str:
        """Add a sequence, or fill in blanks if it's already there."""
        sequence = format_sequence(residues)
        seq_id = sequence_id(sequence)
        row = self.rows.setdefault(seq_id, dict.fromkeys(LIBRARY_COLUMNS, ''))
        if row['sequence'] not in ('', sequence):
            raise ValueError(f"two different sequences have the ID {seq_id}")
        row.update(sequence_id=seq_id, sequence=sequence)
        if row['kind'] in ('', 'other'):
            row.update(kind=kind, parent_id=parent_id, mutations=mutations)
        if accession and not row['accession']:
            row['accession'] = accession
        if accession:
            self._accessions[accession] = seq_id
        if name:
            self.name(seq_id, name)
        return seq_id

    def name(self, seq_id: str, name: str) -> None:
        if ';' in name:
            raise ValueError(f"name '{name}' can't contain ';'")
        if self._names.setdefault(name.lower(), seq_id) != seq_id:
            raise ValueError(f"name '{name}' already refers to a different sequence")
        names = [n for n in self.rows[seq_id]['names'].split(';') if n]
        if name.lower() not in (n.lower() for n in names):
            self.rows[seq_id]['names'] = ';'.join([*names, name])

    def from_accession(self, accession: str) -> str:
        accession = accession.upper()
        if accession not in self._accessions:
            try:
                sequence = self._fetch(accession)
            except OSError as e:
                raise ValueError(f"couldn't download {accession} from UniProt: {e}") from e
            self.add(parse_sequence(sequence), kind='wild type', accession=accession)
        return self._accessions[accession]

    def find(self, reference: str) -> str:
        """Resolve a parent given as a name, sequence ID or accession."""
        if not reference or reference.lower() in _WILD_TYPE:
            return self.target_id
        if reference in self.rows:
            return reference
        if reference.lower() in self._names:
            return self._names[reference.lower()]
        if _ACCESSION_RE.fullmatch(reference.upper()):
            return self.from_accession(reference)
        raise ValueError(f"unknown parent '{reference}'")

    def add_mutant(self, parent_id: str, mutations, name: str = '') -> str:
        residues = apply_mutations(self.residues(parent_id), mutations)
        return self.add(residues, name, **self._describe(parent_id, residues))

    def add_sequence(self, text: str, parent_id: str = '', name: str = '',
                     accession: str = '') -> str:
        residues = parse_sequence(text)
        about = {'kind': 'wild type' if accession else 'other'}
        if parent_id and not accession:
            about = self._describe(parent_id, residues)
        return self.add(residues, name, accession=accession.upper(), **about)

    def _describe(self, parent_id: str, residues: Sequence[str]) -> dict:
        parent = self.residues(parent_id)
        if len(parent) != len(residues):
            return {'kind': 'other', 'parent_id': parent_id}
        changes = differences(parent, residues)
        if not changes:
            return {'kind': self.rows[parent_id]['kind']}
        return {'kind': 'single mutant' if len(changes) == 1 else 'multi-mutant',
                'parent_id': parent_id, 'mutations': format_mutations(changes)}

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(list(self.rows.values()), columns=LIBRARY_COLUMNS)


def _resolve_row(row: dict, library: Library, offset: int) -> str:
    """Add the sequence one CSV row describes and return its ID."""
    sequence, accession, name = row['sequence'], row['accession'], row['name']
    mutation, position, parent = row['mutation'], row['position'], row['parent']

    if sequence and not mutation:
        return library.add_sequence(
            sequence, library.find(parent) if parent else '', name, accession)
    if not mutation:
        if accession:
            seq_id = library.from_accession(accession)
            if name:
                library.name(seq_id, name)
            return seq_id
        raise ValueError("no mutation, sequence or accession")

    if parent and accession:
        raise ValueError("give a parent or an accession with a mutation, not both")
    parent_id = library.from_accession(accession) if accession else library.find(parent)

    if mutation.lower() in _WILD_TYPE:
        seq_id = parent_id
        if name:
            library.name(seq_id, name)
    else:
        if position:
            if not re.fullmatch(r'\d+(\.0+)?', position):
                raise ValueError(f"position '{position}' isn't a whole number")
            site = int(float(position))
            if not re.search(r'\d', mutation):
                residues = library.residues(parent_id)
                if not 1 <= site + offset <= len(residues):
                    raise ValueError(f"position {site + offset} is outside the parent "
                                     f"sequence (1-{len(residues)})")
                mutation = f"[{residues[site + offset - 1]}]{site}{mutation}"
        changes = parse_mutations(mutation, offset)
        if position and [c[1] for c in changes] != [site + offset]:
            raise ValueError(f"position {site} doesn't match mutation {mutation}")
        seq_id = library.add_mutant(parent_id, changes, name)

    if sequence and sequence_id(format_sequence(parse_sequence(sequence))) != seq_id:
        raise ValueError(f"the sequence doesn't match mutation {mutation}")
    return seq_id


def import_experiment(project, csv_path, name: str, values: Sequence[str], *,
                      columns: Optional[Dict[str, str]] = None,
                      units: Optional[Dict[str, str]] = None,
                      conditions: Optional[Dict[str, str]] = None,
                      construct: str = '', notes: str = '', offset: int = 0,
                      dry_run: bool = False,
                      fetch: Callable[[str], str] = _uniprot_sequence) -> dict:
    """Import a CSV and return a summary. See the module docstring.

    `values` are the columns holding measurements. `columns` maps roles from
    COLUMN_NAMES to column names, for any that aren't detected. `offset` is
    added to positions in the file to get positions in the parent sequence.
    An experiment with the same name is replaced.
    """
    from .project import _NAME_RE, BeakProjectError, _drop_none

    csv_path = Path(csv_path).expanduser()
    if not _NAME_RE.match(name):
        raise BeakProjectError(
            f"Invalid experiment name '{name}'. Use letters, digits, '_' or '-'.")
    try:
        table = pd.read_csv(csv_path, dtype=str, keep_default_na=False,
                            encoding='utf-8-sig')
    except (OSError, ValueError) as e:
        raise BeakProjectError(f"Could not read {csv_path}: {e}") from e

    values = list(dict.fromkeys(values))
    roles = {**detect_columns([c for c in table.columns if c not in values]),
             **(columns or {})}
    missing = [c for c in (*values, *roles.values()) if c not in table.columns]
    if missing or not values:
        problem = f"Columns not in the file: {', '.join(missing)}" if missing \
            else "Name at least one column of measurements"
        raise BeakProjectError(
            f"{problem}. The file has: {', '.join(map(str, table.columns))}")
    if not {'mutation', 'sequence', 'accession'} & set(roles):
        raise BeakProjectError(
            "No mutation, sequence or accession column found. The file has: "
            + ', '.join(map(str, table.columns)))
    unknown = sorted(set(units or {}) - set(values))
    if unknown:
        raise BeakProjectError(f"Units given for unknown columns: {', '.join(unknown)}")

    errors = error_columns(table.columns, values)
    used = {*values, *roles.values(), *(column for column, _ in errors.values())}
    context = {c: f'context_{c}' if c in MEASUREMENT_COLUMNS + ['experiment'] else c
               for c in table.columns if c not in used}

    with project.mutate() as manifest:
        others = [e for e in manifest.get('experiments') or [] if e.get('name') != name]
        target = manifest.get('target') or {}
        accession = target.get('uniprot_id') or ''
        library = Library(
            _rows_in_use(project, others), parse_sequence(_read_fasta(project.target_sequence_path)),
            [n for n in (accession, target.get('uniprot_name')) if n], accession, fetch)
        already = set(library.rows)

        records, problems, skipped = [], [], 0
        rows = table.to_dict('records')
        # Full sequences first, so a mutant can name a parent further down.
        order = sorted(range(len(rows)),
                       key=lambda i: bool(roles.get('mutation') and
                                          rows[i][roles['mutation']].strip()))
        for i in order:
            row = rows[i]
            try:
                parsed = {v: parse_value(row[v]) for v in values}
                if not any(parsed.values()):
                    skipped += 1
                    continue
                seq_id = _resolve_row(
                    {role: row[roles[role]].strip() if role in roles else ''
                     for role in COLUMN_NAMES}, library, offset)
                for prop, result in parsed.items():
                    if result is None:
                        continue
                    column, kind = errors.get(prop, (None, ''))
                    error = parse_value(row[column]) if column else None
                    records.append((i, {
                        'sequence_id': seq_id, 'property': prop,
                        'value': result[0], 'limit': result[1],
                        'unit': (units or {}).get(prop, ''),
                        'error': error[0] if error else None,
                        'error_type': kind if error else '',
                        'replicate': row[roles['replicate']].strip()
                        if 'replicate' in roles else '',
                        **{new: row[old].strip() for old, new in context.items()},
                    }))
            except ValueError as e:
                problems.append((i, str(e)))

        if problems:
            problems.sort()
            shown = [f"  line {i + 2}: {text}" for i, text in problems[:_MAX_ERRORS_SHOWN]]
            if len(problems) > len(shown):
                shown.append(f"  and {len(problems) - len(shown)} more")
            raise BeakProjectError(
                f"{len(problems)} of {len(rows)} rows can't be imported, so nothing "
                "was changed:\n" + "\n".join(shown))
        if not records:
            raise BeakProjectError("No measurements found in the file.")

        records.sort(key=lambda r: r[0])
        measurements = pd.DataFrame(
            [r for _, r in records], columns=MEASUREMENT_COLUMNS + list(context.values()))
        for column in ('value', 'error'):
            measurements[column] = measurements[column].astype(float)
        ids = set(measurements['sequence_id'])
        kinds = pd.Series([library.rows[i]['kind'] for i in sorted(ids)]).value_counts()
        summary = {
            'experiment': name,
            'replaced': len(others) != len(manifest.get('experiments') or []),
            'n_measurements': len(measurements),
            'n_sequences': len(ids),
            'n_new_sequences': len(ids - already),
            'kinds': {k: int(n) for k, n in kinds.items()},
            'columns': roles,
            'errors': {prop: column for prop, (column, _) in errors.items()},
            'context_columns': list(context),
            'rows_skipped': skipped,
            'dry_run': dry_run,
        }
        if dry_run:
            return summary

        folder = project.path / 'experiments' / name
        folder.mkdir(parents=True, exist_ok=True)
        (project.path / 'library').mkdir(exist_ok=True)
        if csv_path.resolve() != (folder / 'raw.csv').resolve():
            shutil.copy2(csv_path, folder / 'raw.csv')
        _write(library.frame(), project.path / 'library' / 'sequences.parquet')
        _write(measurements, folder / 'measurements.parquet')
        manifest['experiments'] = others + [_drop_none({
            'name': name,
            'file': f'experiments/{name}/raw.csv',
            'source': str(csv_path.resolve()),
            'imported_at': datetime.now(),
            'property_cols': values,
            'columns': roles,
            'units': units or None,
            'conditions': conditions or None,
            'construct': construct or None,
            'notes': notes or None,
            'offset': offset,
            'n_measurements': len(measurements),
            'n_sequences': len(ids),
        })]
    return summary


def _write(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix('.tmp')
    frame.to_parquet(temporary, index=False)
    os.replace(temporary, path)


def _rows_in_use(project, experiments: Sequence[dict]) -> List[dict]:
    """Library rows that `experiments` or their parents refer to.

    Leaving out the rest means correcting and re-importing a file doesn't
    keep sequences from the faulty version.
    """
    rows = {r['sequence_id']: r for r in load_library(project).to_dict('records')}
    wanted = set(load_measurements(project, [e['name'] for e in experiments])['sequence_id'])
    keep = set()
    while wanted:
        seq_id = wanted.pop()
        if seq_id in rows and seq_id not in keep:
            keep.add(seq_id)
            wanted.add(rows[seq_id]['parent_id'])
    return [row for seq_id, row in rows.items() if seq_id in keep]


def load_library(project) -> pd.DataFrame:
    """The project's unique sequences, one row each."""
    path = project.path / 'library' / 'sequences.parquet'
    return pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=LIBRARY_COLUMNS)


def load_measurements(project, names: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """Measurements from the named experiments, or from all of them."""
    if names is None:
        names = [e['name'] for e in project.manifest().get('experiments') or []]
    frames = []
    for name in names:
        path = project.path / 'experiments' / name / 'measurements.parquet'
        if path.exists():
            frame = pd.read_parquet(path)
            frame.insert(0, 'experiment', name)
            frames.append(frame)
    if not frames:
        return pd.DataFrame(columns=['experiment'] + MEASUREMENT_COLUMNS)
    return pd.concat(frames, ignore_index=True)
