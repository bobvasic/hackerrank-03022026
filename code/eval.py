"""Self-evaluation against `sample_support_tickets.csv` (the 9 labeled rows).

Reports accuracy on `status` and `request_type` (closed enums) plus
qualitative side-by-side `product_area` and `response` snippets so we can
manually spot regressions before the final run.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import pandas as pd
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

# Load .env from repo root (parent of this script's directory).
load_dotenv(dotenv_path=Path(__file__).resolve().parent.parent / ".env", override=False)

from agent import TriageAgent
from schemas import RequestType, Status, TicketInput


def _normalize_status(s: str) -> str:
    s = (s or "").strip().lower()
    if s in ("replied", "reply"):
        return "replied"
    if s in ("escalated", "escalate"):
        return "escalated"
    return s


def _normalize_rt(r: str) -> str:
    return (r or "").strip().lower().replace("-", "_").replace(" ", "_")


def evaluate(repo_root: Path, sample_csv: Path) -> None:
    console = Console()
    agent = TriageAgent(repo_root=repo_root)
    agent.load()

    df = pd.read_csv(sample_csv).fillna("")
    cols = {c.lower(): c for c in df.columns}

    table = Table(title="Self-eval on sample_support_tickets.csv", expand=True)
    table.add_column("#")
    table.add_column("Subject", overflow="fold", max_width=24)
    table.add_column("Co", max_width=10)
    table.add_column("Status (gold/pred)")
    table.add_column("ReqType (gold/pred)")
    table.add_column("Match", justify="center")

    n = 0
    correct_status = 0
    correct_rt = 0
    for i, row in df.iterrows():
        ticket = TicketInput(
            issue=str(row[cols["issue"]]),
            subject=str(row[cols["subject"]]) if "subject" in cols else "",
            company=str(row[cols["company"]]) if "company" in cols else "None",
        )
        result = agent.triage(ticket)
        gold_status = _normalize_status(str(row[cols["status"]]))
        pred_status = result.decision.status.value
        gold_rt = _normalize_rt(str(row[cols.get("request type", cols.get("request_type"))]))
        pred_rt = result.decision.request_type.value

        ok_s = pred_status == gold_status
        ok_r = pred_rt == gold_rt
        n += 1
        correct_status += int(ok_s)
        correct_rt += int(ok_r)

        table.add_row(
            str(i + 1),
            str(row[cols["subject"]])[:24] if "subject" in cols else "",
            ticket.company,
            f"{gold_status} / {pred_status}",
            f"{gold_rt} / {pred_rt}",
            ("✅" if ok_s and ok_r else ("⚠️" if ok_s or ok_r else "❌")),
        )

    console.print(table)
    console.print(f"[bold]Status accuracy:[/] {correct_status}/{n} = {correct_status/n:.0%}")
    console.print(f"[bold]Request-type accuracy:[/] {correct_rt}/{n} = {correct_rt/n:.0%}")


def main():
    p = argparse.ArgumentParser(description="Self-eval the triage agent.")
    p.add_argument("--repo-root", default="..", help="Path to the repo root (default: ..)")
    p.add_argument("--sample", default="../support_tickets/sample_support_tickets.csv")
    args = p.parse_args()
    evaluate(Path(args.repo_root).resolve(), Path(args.sample).resolve())


if __name__ == "__main__":
    main()
