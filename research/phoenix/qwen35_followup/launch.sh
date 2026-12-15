#!/bin/bash
export PYTHONPATH="$HOME/fen-screening-20261113/deps5:$HOME/fen-screening-20261113/torch26"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
for case_id in 1 2 3; do
    printf 'START %s %s\n' "$case_id" "$(date -u +%FT%TZ)"
    "$HOME/tfm-env/bin/python" -u case.py "$case_id" >"case-${case_id}.log" 2>&1
    rc=$?
    printf 'EXIT %s %s %s\n' "$case_id" "$rc" "$(date -u +%FT%TZ)"
done
printf 'FINISHED %s\n' "$(date -u +%FT%TZ)"
