"""Exact numbers belong in code, not in the model's head.
Usage: python stats.py tasks.csv 2027-01-04        (the Monday of the week to report)"""
import csv, sys
from datetime import date, timedelta


def stats(path, week_start: date):
    week_end = week_start + timedelta(days=7)                 # the week is [Monday, next Monday)
    in_week = lambda d: bool(d) and week_start <= date.fromisoformat(d) < week_end
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    opened = [r for r in rows if in_week(r["opened"])]
    closed = [r for r in rows if in_week(r["closed"])]       # closed this week, whenever it was opened
    days = [(date.fromisoformat(r["closed"]) - date.fromisoformat(r["opened"])).days for r in closed]
    avg = sum(days) / len(days) if days else 0
    still_open = [r for r in rows if not r["closed"] and date.fromisoformat(r["opened"]) < week_end]
    return (f"Week of {week_start}: {len(closed)} tasks closed, {len(opened)} opened, "
            f"{len(still_open)} still open, average {avg:.1f} days to close")


if __name__ == "__main__":
    print(stats(sys.argv[1], date.fromisoformat(sys.argv[2])))
