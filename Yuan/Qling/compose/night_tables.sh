#!/bin/bash
# regenerate the tables of the overnight campaign every 20 minutes until the collection loop has finished
cd /home/lqin/one/Yuan/Qling/.claude/worktrees/compassionate-murdock-a2d6d2/Yuan/Qling
while true; do
  /home/lqin/miniconda3/envs/one/bin/python paper_rss/night_report.py > reports/night_1125_tables_zh.md.tmp 2>/dev/null && mv reports/night_1125_tables_zh.md.tmp reports/night_1125_tables_zh.md
  grep -q 'post finished' compose/runs/night_post.log 2>/dev/null && break
  sleep 1200
done
