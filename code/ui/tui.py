"""Textual TUI: interactive demo of the triage agent.

Layout:
  ┌──────────────┬───────────────────────────────┐
  │ Ticket List  │  Decision panel               │
  │  (DataTable) ├───────────────────────────────┤
  │              │  Trace + retrieved docs       │
  └──────────────┴───────────────────────────────┘

Usage: `python main.py --tui`
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import pandas as pd
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import (
    DataTable,
    Footer,
    Header,
    Static,
    Input,
    Button,
    TabbedContent,
    TabPane,
)
from textual.reactive import reactive

from agent import TriageAgent, TriageResult
from schemas import TicketInput


class DecisionPanel(Static):
    """Right-top: shows the agent's final decision."""

    def render_decision(self, res: Optional[TriageResult]) -> str:
        if res is None:
            return "[dim]Pick a ticket on the left to triage it.[/dim]"
        d = res.decision
        status_color = "green" if d.status.value == "replied" else "red"
        return (
            f"[b]Company used[/b]  : {res.company_used}\n"
            f"[b]Status[/b]        : [{status_color}]{d.status.value.upper()}[/]\n"
            f"[b]Request Type[/b]  : {d.request_type.value}\n"
            f"[b]Product Area[/b]  : {d.product_area}\n"
            f"[b]Risk Flags[/b]    : {', '.join(res.risk_flags) or '(none)'}\n\n"
            f"[b]Response[/b]\n{d.response}\n\n"
            f"[b]Justification[/b]\n{d.justification}"
        )


class TracePanel(Static):
    """Right-bottom tab 1: the per-step reasoning trace."""

    def render_trace(self, res: Optional[TriageResult]) -> str:
        if res is None:
            return "[dim]No trace yet.[/dim]"
        out = []
        for step in res.trace:
            out.append(f"[cyan]» {step.name}[/cyan]\n  {step.detail or '(no detail)'}")
        return "\n\n".join(out)


class DocsPanel(Static):
    """Right-bottom tab 2: retrieved documents."""

    def render_docs(self, res: Optional[TriageResult]) -> str:
        if res is None or not res.retrieved:
            return "[dim]No documents retrieved.[/dim]"
        out = []
        for i, c in enumerate(res.retrieved, 1):
            text = c.text[:600].replace("\n", " ")
            out.append(
                f"[b]Doc {i}[/b]  score={c.score:.4f}  [yellow]{c.title}[/yellow]\n"
                f"  [dim]{c.source_url}[/dim]\n"
                f"  {text}…"
            )
        return "\n\n".join(out)


class TriageTUI(App):
    CSS = """
    Screen { layout: horizontal; }
    #left { width: 40%; }
    #right { width: 60%; }
    DataTable { height: 100%; }
    .panel { padding: 1; border: solid $accent; }
    """

    BINDINGS = [
        ("q", "quit", "Quit"),
        ("r", "refresh", "Triage selected"),
    ]

    def __init__(self, repo_root: Path, input_csv: Path):
        super().__init__()
        self.repo_root = repo_root
        self.input_csv = input_csv
        self.agent = TriageAgent(repo_root=repo_root)
        self.df: pd.DataFrame
        self.last_result: Optional[TriageResult] = None

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with Horizontal():
            with Vertical(id="left", classes="panel"):
                yield Static("[b]Tickets[/b]  (↑/↓ to select, Enter to triage)")
                yield DataTable(id="tickets", cursor_type="row", zebra_stripes=True)
            with Vertical(id="right", classes="panel"):
                yield DecisionPanel(id="decision")
                with TabbedContent(initial="trace"):
                    with TabPane("Reasoning Trace", id="trace"):
                        yield TracePanel(id="trace_panel")
                    with TabPane("Retrieved Docs", id="docs"):
                        yield DocsPanel(id="docs_panel")
        yield Footer()

    def on_mount(self) -> None:
        self.title = "HackerRank Orchestrate — Multi-Domain Support Triage"
        self.sub_title = str(self.input_csv.name)
        self.df = pd.read_csv(self.input_csv).fillna("")
        cols = {c.lower(): c for c in self.df.columns}
        self.col_map = cols

        table = self.query_one("#tickets", DataTable)
        table.add_columns("#", "Company", "Subject", "Issue (preview)")
        for i, row in self.df.iterrows():
            company = str(row[cols["company"]]) if "company" in cols else "None"
            subject = str(row[cols["subject"]]) if "subject" in cols else ""
            issue = str(row[cols["issue"]])[:60].replace("\n", " ")
            table.add_row(str(i + 1), company, subject[:24], issue)

        self.query_one("#decision", DecisionPanel).update(
            "[dim]Loading agent (first run downloads the embedding model)…[/dim]"
        )
        self.set_timer(0.1, self._load_agent)

    def _load_agent(self) -> None:
        self.agent.load()
        self.query_one("#decision", DecisionPanel).update(
            "[dim]Pick a ticket on the left and press Enter (or 'r') to triage.[/dim]"
        )

    def _triage_row(self, idx: int) -> None:
        if idx < 0 or idx >= len(self.df):
            return
        row = self.df.iloc[idx]
        cols = self.col_map
        ticket = TicketInput(
            issue=str(row[cols["issue"]]),
            subject=str(row[cols["subject"]]) if "subject" in cols else "",
            company=str(row[cols["company"]]) if "company" in cols else "None",
        )
        self.query_one("#decision", DecisionPanel).update("[dim]Triaging…[/dim]")
        result = self.agent.triage(ticket)
        self.last_result = result
        self.query_one("#decision", DecisionPanel).update(
            DecisionPanel().render_decision(result)
        )
        self.query_one("#trace_panel", TracePanel).update(
            TracePanel().render_trace(result)
        )
        self.query_one("#docs_panel", DocsPanel).update(
            DocsPanel().render_docs(result)
        )

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        self._triage_row(event.cursor_row)

    def action_refresh(self) -> None:
        table = self.query_one("#tickets", DataTable)
        self._triage_row(table.cursor_row)


def run_tui(repo_root: Path, input_csv: Path) -> None:
    app = TriageTUI(repo_root=repo_root, input_csv=input_csv)
    app.run()


__all__ = ["run_tui", "TriageTUI"]
