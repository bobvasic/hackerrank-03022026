"""Plain CLI runner: read input CSV, triage every row, write output CSV.

Used by `python main.py` (default mode). Produces:
  support_tickets/output.csv
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import List

import pandas as pd
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn

from agent import TriageAgent
from schemas import AgentDecision, TicketInput

OUTPUT_COLUMNS = [
    "issue",
    "subject",
    "company",
    "response",
    "product_area",
    "status",
    "request_type",
    "justification",
]


def run_batch(repo_root: Path, input_csv: Path, output_csv: Path) -> List[AgentDecision]:
    console = Console()
    console.print(f"[bold cyan]Loading agent[/]: {repo_root}")

    agent = TriageAgent(repo_root=repo_root)
    agent.load()

    df = pd.read_csv(input_csv).fillna("")
    # Normalize column names: support both lower- and Capital-case headers.
    cols = {c.lower(): c for c in df.columns}
    issue_col = cols.get("issue")
    subject_col = cols.get("subject")
    company_col = cols.get("company")

    decisions: List[AgentDecision] = []
    rows: List[dict] = []

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Triaging tickets…", total=len(df))
        for i, row in df.iterrows():
            ticket = TicketInput(
                issue=str(row[issue_col]) if issue_col else "",
                subject=str(row[subject_col]) if subject_col else "",
                company=str(row[company_col]) if company_col else "None",
            )
            result = agent.triage(ticket)
            decisions.append(result.decision)
            rows.append(result.decision.to_row())
            progress.update(task, advance=1)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS, quoting=csv.QUOTE_ALL)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
    console.print(f"[bold green]Wrote {len(rows)} rows[/] → {output_csv}")
    return decisions


__all__ = ["run_batch", "OUTPUT_COLUMNS"]
