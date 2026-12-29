"""Modal to import a CSV of experimental measurements into a project.

Two-stage flow:
    1. Enter the CSV path and click `Preview`.
    2. The first 5 rows render in a DataTable. The pos/pert column
       dropdowns are populated from the actual header. Numeric columns
       get auto-suggested as property columns. Hit `Import` to import.

The import itself is `project/experiments.py`, shared with
`beak project import`. Re-import with the same name overwrites.
"""

from pathlib import Path
from typing import List, Optional

from textual import work
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, DataTable, Input, Label, Select

from ...project import BeakProject


class ImportExperimentModal(ModalScreen[Optional[str]]):
    """Pick CSV → preview → choose columns → import."""

    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    DEFAULT_CSS = """
    ImportExperimentModal #csv-preview {
        height: 8;
        margin: 1 0;
    }
    ImportExperimentModal #csv-preview.-empty { display: none; }
    ImportExperimentModal Input { margin-bottom: 1; }
    ImportExperimentModal Select { margin-bottom: 1; }
    ImportExperimentModal #path-row Input { width: 1fr; }
    ImportExperimentModal #path-row Button { width: auto; margin-left: 1; }
    """

    def __init__(self, project: BeakProject) -> None:
        super().__init__()
        self._project = project
        self._columns: List[str] = []

    def compose(self) -> ComposeResult:
        with Vertical(id="modal-body"):
            yield Label(
                f"[bold]Import experiment · {self._project.name}[/bold]",
                id="modal-title",
            )
            yield Label("[dim]One row per protein: a mutation, sequence, or UniProt accession[/dim]")
            yield Label("")

            yield Label("CSV file path")
            with Horizontal(id="path-row"):
                yield Input(placeholder="/path/to/measurements.csv", id="csv-path")
                yield Button("Preview", id="preview-btn")

            preview = DataTable(id="csv-preview", classes="-empty")
            preview.cursor_type = "none"
            yield preview

            yield Label("Experiment name")
            yield Input(placeholder="e.g. dms_round1", id="exp-name")

            yield Label("Position column (only if separate from the mutation)")
            yield Select([("(preview first)", "")], value="", id="pos-select",
                         allow_blank=True)
            yield Label("Mutation column")
            yield Select([("(preview first)", "")], value="", id="pert-select",
                         allow_blank=True)
            yield Label("Property columns (comma-separated)")
            yield Input(placeholder="auto-filled from numeric columns",
                        id="prop-cols")

            yield Label("", id="status-line")

            with Horizontal(id="modal-buttons"):
                yield Button("Cancel", id="cancel-btn")
                yield Button("Import", id="submit-btn", variant="primary")

    def action_cancel(self) -> None:
        self.dismiss(None)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "cancel-btn":
            self.action_cancel()
        elif event.button.id == "preview-btn":
            self._do_preview()
        elif event.button.id == "submit-btn":
            self._do_import()

    # ---- Preview ----

    def _do_preview(self) -> None:
        path = Path(self.query_one("#csv-path", Input).value.strip()).expanduser()
        if not path.exists():
            self._set_status(f"[red]File not found: {path}[/red]")
            return

        try:
            import pandas as pd
            df = pd.read_csv(path, nrows=5)
        except Exception as e:  # noqa: BLE001
            self._set_status(f"[red]Could not read CSV: {e}[/red]")
            return

        columns = list(df.columns)
        self._columns = columns

        # Populate the head preview table.
        table = self.query_one("#csv-preview", DataTable)
        table.clear(columns=True)
        for col in columns:
            table.add_column(str(col))
        for _, row in df.iterrows():
            table.add_row(*[str(v) for v in row.tolist()])
        table.remove_class("-empty")

        # Populate column dropdowns.
        opts = [(c, c) for c in columns]
        pos_sel = self.query_one("#pos-select", Select)
        pert_sel = self.query_one("#pert-select", Select)
        pos_sel.set_options(opts)
        pert_sel.set_options(opts)
        from ...project.experiments import detect_columns, error_columns
        roles = detect_columns(columns)
        if "position" in roles:
            pos_sel.value = roles["position"]
        if "mutation" in roles:
            pert_sel.value = roles["mutation"]

        # Suggest the numeric columns that aren't positions, replicates or errors.
        numeric = [c for c in df.select_dtypes(include="number").columns
                   if c not in roles.values()]
        errors = {column for column, _ in error_columns(columns, numeric).values()}
        self.query_one("#prop-cols", Input).value = ",".join(
            c for c in numeric if c not in errors)

        self._set_status(f"[green]Loaded {len(columns)} columns from {path.name}[/green]")

    # ---- Import ----

    def _do_import(self) -> None:
        path = Path(self.query_one("#csv-path", Input).value.strip()).expanduser()
        name = self.query_one("#exp-name", Input).value.strip()
        # An unset Select holds a sentinel object, or "" before the preview.
        chosen = {
            role: value for role, value in (
                ("position", self.query_one("#pos-select", Select).value),
                ("mutation", self.query_one("#pert-select", Select).value),
            ) if isinstance(value, str) and value
        }
        prop_cols = [
            c.strip() for c in self.query_one("#prop-cols", Input).value.split(",")
            if c.strip()
        ]

        if not path.exists():
            self._set_status(f"[red]File not found: {path}[/red]")
            return
        if not name:
            self._set_status("[red]Experiment name is required.[/red]")
            return
        if not self._columns:
            self._set_status("[red]Preview the file first.[/red]")
            return
        self._set_status("[dim]Importing…[/dim]")
        self._run_import(path, name, prop_cols, chosen)

    @work(thread=True, exclusive=True, group="experiment-import")
    def _run_import(self, path: Path, name: str, prop_cols: List[str],
                    chosen: dict) -> None:
        """Off the UI thread, since accessions are looked up on UniProt."""
        try:
            self._project.import_experiment(path, name, prop_cols, columns=chosen)
        except Exception as e:  # noqa: BLE001
            self.app.call_from_thread(self._show_error, str(e))
            return
        self.app.call_from_thread(self._finish, name)

    def _finish(self, name: str) -> None:
        if self.is_attached:
            self.dismiss(name)

    def _show_error(self, message: str) -> None:
        from rich.text import Text
        try:
            self.query_one("#status-line", Label).update(Text(message, style="red"))
        except Exception:  # noqa: BLE001 - the modal may be closed by now
            pass

    def _set_status(self, msg: str) -> None:
        self.query_one("#status-line", Label).update(msg)
