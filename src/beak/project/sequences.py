"""Sequence notation, IDs and mutations for imported variants.

A sequence is a list of residues. Standard residues are one letter and
non-canonical ones are codes from `residues.py`, written in brackets:
`MAG[AHA]L`. The ID is a hash of that text, so the same protein gets the same
ID in every project.
"""

import hashlib
import re
from typing import List, Sequence, Tuple

from .residues import NONCANONICAL

# The 20 standard amino acids, plus selenocysteine (U) and pyrrolysine (O).
STANDARD = frozenset('ACDEFGHIKLMNPQRSTVWYUO')

_THREE_LETTER = {
    'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C', 'GLN': 'Q',
    'GLU': 'E', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I', 'LEU': 'L', 'LYS': 'K',
    'MET': 'M', 'PHE': 'F', 'PRO': 'P', 'SER': 'S', 'THR': 'T', 'TRP': 'W',
    'TYR': 'Y', 'VAL': 'V', 'SEC': 'U', 'PYL': 'O',
}
_CODES = {spelling.upper(): code
          for code, (_, others) in NONCANONICAL.items()
          for spelling in (code, *others)}

_TOKEN_RE = re.compile(r'\[([^\[\]]+)\]|(.)', re.S)
_MUTATION_RE = re.compile(
    r'(?:p\.)?(\[[^\[\]]+\]|[A-Za-z]{3}|[A-Za-z])(\d+)(\[[^\[\]]+\]|[A-Za-z]\w*|\*)')
_SEPARATOR_RE = re.compile(r'[/:;,+\s]+')

Mutation = Tuple[str, int, str]    # (from, 1-based position, to)


def residue(text: str) -> str:
    """Normalize one residue to its letter or non-canonical code."""
    key = text.strip().strip('[]').upper()
    if key in STANDARD:
        return key
    if key in _THREE_LETTER:
        return _THREE_LETTER[key]
    if key in _CODES:
        return _CODES[key]
    if key == '*':
        raise ValueError("stop codons aren't supported; give the full sequence instead")
    if key == 'X':
        raise ValueError("'X' doesn't say which residue is there")
    raise ValueError(
        f"unknown residue '{text}'; non-canonical residues are listed in "
        f"beak/project/residues.py")


def parse_sequence(text: str) -> List[str]:
    """Split sequence text into residues. A trailing `*` is ignored."""
    text = re.sub(r'\s+', '', text)
    if text.endswith('*'):
        text = text[:-1]
    if not text:
        raise ValueError("empty sequence")
    return [residue(code or letter) for code, letter in _TOKEN_RE.findall(text)]


def format_sequence(residues: Sequence[str]) -> str:
    return ''.join(r if len(r) == 1 else f'[{r}]' for r in residues)


def sequence_id(sequence: str) -> str:
    """ID for sequence text as returned by `format_sequence`."""
    return 'seq_' + hashlib.sha256(sequence.encode('ascii')).hexdigest()[:12]


def parse_mutations(text: str, offset: int = 0) -> List[Mutation]:
    """Parse `A123G`, `Ala123Gly`, `A123aha` or several, such as `A123G/L45F`.

    `offset` is added to each position. Returns mutations sorted by position.
    """
    mutations = []
    for part in filter(None, _SEPARATOR_RE.split(text.strip())):
        match = _MUTATION_RE.fullmatch(part)
        if not match:
            raise ValueError(f"can't read mutation '{part}'; expected something like A123G")
        old, position, new = match.groups()
        mutations.append((residue(old), int(position) + offset, residue(new)))
    if not mutations:
        raise ValueError("no mutation given")
    positions = [m[1] for m in mutations]
    if len(set(positions)) != len(positions):
        raise ValueError(f"'{text}' changes the same position twice")
    return sorted(mutations, key=lambda m: m[1])


def format_mutations(mutations: Sequence[Mutation]) -> str:
    return '/'.join(f'{old}{position}{new}' for old, position, new in mutations)


def apply_mutations(parent: Sequence[str], mutations: Sequence[Mutation]) -> List[str]:
    """Apply mutations, checking that each one matches the parent."""
    result = list(parent)
    for old, position, new in mutations:
        if not 1 <= position <= len(parent):
            raise ValueError(f"{old}{position}{new} is outside the parent sequence "
                             f"(1-{len(parent)})")
        if parent[position - 1] != old:
            raise ValueError(f"{old}{position}{new} expects {old} at position {position}, "
                             f"but the parent has {parent[position - 1]}")
        result[position - 1] = new
    return result


def differences(parent: Sequence[str], variant: Sequence[str]) -> List[Mutation]:
    """Substitutions between two sequences of equal length."""
    if len(parent) != len(variant):
        raise ValueError("sequences differ in length")
    return [(a, i, b) for i, (a, b) in enumerate(zip(parent, variant), 1) if a != b]
