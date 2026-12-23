"""MkDocs hook: fill in the database table from beak's own definitions."""

import runpy
from pathlib import Path

MARKER = "<!-- database-table -->"
SOURCE = Path(__file__).parents[1] / "src/beak/remote/databases.py"


def database_table() -> str:
    databases = runpy.run_path(str(SOURCE))["DATABASES"]
    lines = []
    for molecule in ("protein", "nucleotide"):
        lines += [f"### {molecule.capitalize()}", "",
                  "| Alias | Database | Contents | `beak taxonomy` | Alias points to |",
                  "| --- | --- | --- | --- | --- |"]
        for alias, db in sorted(databases.items()):
            if db.molecule == molecule:
                lines.append(
                    f"| `{alias}` | [{db.title}]({db.source}) | {db.contents} "
                    f"| {'yes' if db.taxonomy else 'no'} "
                    f"| {'FASTA' if db.is_fasta else 'MMseqs2 database'} |")
        lines.append("")
    return "\n".join(lines)


def on_page_markdown(markdown, **kwargs):
    return markdown.replace(MARKER, database_table())
