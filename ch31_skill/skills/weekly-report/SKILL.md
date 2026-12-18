---
name: weekly-report
description: Create the team's weekly status report from task data. Use when the user asks for a weekly report, status update or progress summary.
---
# Weekly report

1. Collect tasks completed, in progress and blocked this week (from tasks.csv or the user's message).
2. Write three sections: Wins, In progress, Blockers (with owner and next step).
3. Keep it under 300 words. Use plain language, no jargon.
4. Add a "Numbers" line for the reporting week: run `python scripts/stats.py tasks.csv YYYY-MM-DD` (the Monday of that week) and copy its output.
5. Use the layout in template.md.
