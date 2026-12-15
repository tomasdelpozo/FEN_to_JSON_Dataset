#!/bin/bash
export PYTHONPATH="$HOME/fen-screening-20261113/deps5:$HOME/fen-screening-20261113/torch26"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TFM_GGUF_CTX=8192
py="$HOME/tfm-env/bin/python"
run() {
    local model="$1" slug="$2" num="$3" mode="$4"
    printf 'START %s p%s %s %s\n' "$slug" "$num" "$mode" "$(date -u +%FT%TZ)"
    "$py" -u case.py "$model" "$num" "$mode" >"$slug-p$num-$mode.log" 2>&1
    printf 'EXIT %s p%s %s rc=%s %s\n' "$slug" "$num" "$mode" "$?" "$(date -u +%FT%TZ)"
}
run 'Gemma 3 4B' gemma3-4b 1 probe-fp16
run 'Gemma 3 4B' gemma3-4b 1 probe-fp32
for case_id in 1 2 3; do run 'Qwen3 8B' qwen3-8b "$case_id" original; done
for case_id in 1 2 3; do run 'Qwen3 4B' qwen3-4b "$case_id" original; done
run 'DeepSeek R1 Distill Qwen 7B' deepseek-7b 2 original
if "$py" -B -c 'import json; assert json.load(open("gemma3-4b-p1-probe-fp32.json"))["probe"]["pass_probe"]'; then
 for case_id in 1 2 3; do run 'Gemma 3 4B' gemma3-4b "$case_id" fp32; done
fi
printf 'PHASE1_FINISHED %s\n' "$(date -u +%FT%TZ)"
