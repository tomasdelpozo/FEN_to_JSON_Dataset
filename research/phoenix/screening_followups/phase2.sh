#!/bin/bash
export PYTHONPATH="$HOME/fen-screening-20261113/deps5:$HOME/fen-screening-20261113/torch26"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TFM_GGUF_CTX=8192
py="$HOME/tfm-env/bin/python"
until grep -q '^PHASE1_FINISHED' progress.log; do sleep 15; done
run() {
    local script="$1" model="$2" num="$3" mode="$4"
    printf 'START %s p%s %s %s\n' "$model" "$num" "$mode" "$(date -u +%FT%TZ)"
    if [ "$script" = liquid.py ]; then
        "$py" -u "$script" "$num" "$mode" >"$model-p$num-$mode.log" 2>&1
    else
        "$py" -u "$script" 'Gemma 4 E4B' "$num" "$mode" >"$model-p$num-$mode.log" 2>&1
    fi
    printf 'EXIT %s p%s %s rc=%s %s\n' "$model" "$num" "$mode" "$?" "$(date -u +%FT%TZ)"
}
printf 'START Gemma 4 pinned weight download %s\n' "$(date -u +%FT%TZ)"
if HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 "$py" -u -c 'from huggingface_hub import hf_hub_download; revision="4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"; repo="google/gemma-4-E4B-it"; [print(hf_hub_download(repo, filename, revision=revision, token=False)) for filename in ("model.safetensors", "chat_template.jinja")]' >gemma4-download.log 2>&1; then
    run case.py gemma4-e4b 1 probe-fp32
    if "$py" -B -c 'import json; assert json.load(open("gemma4-e4b-p1-probe-fp32.json"))["probe"]["pass_probe"]'; then
        for n in 1 2 3; do run case.py gemma4-e4b "$n" fp32; done
    else
        printf 'Gemma 4 requires a different loader configuration; details in probe output.\n'
    fi
else
    printf 'Gemma 4 checkpoint download failed; details in gemma4-download.log.\n'
fi
for n in 1 2 3; do run liquid.py lfm3-1.7b "$n" original; done
for n in 1 2 3; do
    if "$py" -B -c 'import json,sys; j=json.load(open("lfm3-1.7b-p"+sys.argv[1]+"-original.json")); assert j["finish_reason"] not in ("error","interrupted") and j.get("square_errors") is None' "$n"; then
        run liquid.py lfm3-1.7b "$n" grammar
    fi
done
printf 'ALL_BATCHES_FINISHED %s\n' "$(date -u +%FT%TZ)"
