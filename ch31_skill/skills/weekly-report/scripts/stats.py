"""Exact numbers belong in code, not in the model's head. Usage: python stats.py tasks.csv"""
import csv, sys
from datetime import date


def stats(path):
    rows = list(csv.DictReader(open(path)))
    closed = [r for r in rows if r["status"] == "done"]
    days = [(date.fromisoformat(r["closed"]) - date.fromisoformat(r["opened"])).days for r in closed]
    avg = sum(days) / len(days) if days else 0
    return f"Numbers: {len(closed)} tasks closed, {len(rows) - len(closed)} open, average {avg:.1f} days to close"


if __name__ == "__main__":
    print(stats(sys.argv[1]))
