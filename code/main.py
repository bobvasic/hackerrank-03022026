#!/usr/bin/env python3
"""HackerRank Orchestrate — Multi-Domain Support Triage Agent.

Entry point. Modes:
    python main.py                      # batch run on support_tickets.csv -> output.csv
    python main.py --tui                # interactive Textual TUI demo
    python main.py --eval               # self-eval on the labeled samples
    python main.py --single "the issue" # one-off triage of a single ticket from CLI
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

# Resolve repo root = parent of code/
THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent

# Load .env from repo root (where the user pastes their key).
load_dotenv(dotenv_path=REPO_ROOT / ".env", override=False)


def cmd_batch(args):
    from ui.cli import run_batch

    input_csv = Path(args.input).resolve() if args.input else (
        REPO_ROOT / "support_tickets" / "support_tickets.csv"
    )
    output_csv = Path(args.output).resolve() if args.output else (
        REPO_ROOT / "support_tickets" / "output.csv"
    )
    run_batch(REPO_ROOT, input_csv, output_csv)


def cmd_tui(args):
    from ui.tui import run_tui

    input_csv = Path(args.input).resolve() if args.input else (
        REPO_ROOT / "support_tickets" / "support_tickets.csv"
    )
    run_tui(REPO_ROOT, input_csv)


def cmd_eval(args):
    from eval import evaluate

    sample = Path(args.sample).resolve() if args.sample else (
        REPO_ROOT / "support_tickets" / "sample_support_tickets.csv"
    )
    evaluate(REPO_ROOT, sample)


def cmd_single(args):
    from agent import TriageAgent
    from schemas import TicketInput
    import json

    agent = TriageAgent(repo_root=REPO_ROOT)
    agent.load()
    ticket = TicketInput(issue=args.single, subject=args.subject or "", company=args.company or "None")
    result = agent.triage(ticket)
    print(json.dumps(result.decision.to_row(), indent=2, ensure_ascii=False))
    print("\nTRACE:", file=sys.stderr)
    for step in result.trace:
        print(f"  - {step.name}: {step.detail}", file=sys.stderr)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tui", action="store_true", help="Launch interactive TUI")
    p.add_argument("--eval", action="store_true", help="Run self-eval on sample_support_tickets.csv")
    p.add_argument("--single", metavar="ISSUE", help="Triage a single inline ticket")
    p.add_argument("--subject", default="", help="(with --single) subject")
    p.add_argument("--company", default="None", help="(with --single) company")
    p.add_argument("--input", default=None, help="Input CSV (default: support_tickets/support_tickets.csv)")
    p.add_argument("--output", default=None, help="Output CSV (default: support_tickets/output.csv)")
    p.add_argument("--sample", default=None, help="(with --eval) sample CSV path")
    args = p.parse_args()

    if args.eval:
        cmd_eval(args)
    elif args.tui:
        cmd_tui(args)
    elif args.single:
        cmd_single(args)
    else:
        cmd_batch(args)


if __name__ == "__main__":
    main()
