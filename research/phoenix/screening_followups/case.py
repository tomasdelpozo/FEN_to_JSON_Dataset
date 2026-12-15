import hashlib
import json
import os
import re
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import torch
import transformers
home = Path.home()
sys.path[:0] = [str(home / "tfm-ai-lab"),str(home / "nemotron-fen-study-20261112")]
from core import FIELDS, evaluate, parse, prompt, reference, split_reasoning
from runner import gpu_clear
import lab

here = Path(__file__).parent
manifest = json.loads((here / "manifest.json").read_bytes())
original_bytes = (Path(os.environ.get("SCREENING_ARCHIVE", home / "fen-screening-20261113/results.json"))).read_bytes()
assert hashlib.sha256(original_bytes).hexdigest() in {manifest["archive_sha256"], "1648cd67c62dd0cf50b59dd1fd3cc86a274168845bb8c0ae6e97bc23d02747f0"}
original = json.loads(original_bytes)
design = original["design"]
name, case_number, mode = sys.argv[1:4]
case_number = int(case_number)
case = design["positions"][case_number - 1]
spec = next(m for m in lab.catalog() if m["name"] == name)
key = manifest["models"][name]
diagnostic = mode.startswith("probe-")
row = dict(model=name, revision=key["rev"], mode=mode, position_id=case["id"], fen=case["fen"], reference=case["reference"],
           torch_version=torch.__version__, transformers_version=transformers.__version__,
           started_utc=datetime.now(timezone.utc).isoformat())
path = here / f"{key['slug']}-p{case_number}-{mode}.json"
if name == "Qwen3 4B" and mode == "original" and (here / "skip-qwen3-4b").is_file():
    existing_finish = "already_recorded"
    if not path.exists():
        row.update(finish_reason="skipped_by_user", ended_utc=datetime.now(timezone.utc).isoformat(),
                   note="The user cancelled the remaining Qwen3 4B cases. No generation submitted.")
        with path.open("x", encoding="utf-8") as file:
            json.dump(row, file, ensure_ascii=False, indent=2)
        existing_finish = "skipped_by_user"
    print("RESULT", name, case_number, mode, existing_finish, flush=True)
    raise SystemExit(0)
assert not path.exists()
assert reference(case["fen"]) == case["reference"]

def report_result():
    row["ended_utc"] = datetime.now(timezone.utc).isoformat()
    tmp = path.with_suffix(".tmp")
    with tmp.open("x", encoding="utf-8") as f:
        json.dump(row,f,ensure_ascii=False,indent=2)
    tmp.rename(path)
    print("RESULT",name,case_number,mode,row.get("finish_reason"),row.get("output_tokens"),row.get("probe"),flush=True)

class Progress:
    def __init__(self):
        self.initial = True
        self.n = 0

    def put(self, tensor):
        if self.initial:
            self.initial = False
        else:
            self.n += tensor.numel()
            if self.n % 256 == 0:
                print("TOKENS", self.n, flush=True)

    def end(self):
        pass

def scores(answer, complete):
    e = evaluate(answer,case["reference"],incomplete=not complete)
    candidate = parse(e["canonical"]) if complete and "canonical" in e else None
    boards = e.get("board_metrics")
    files = {f+str(n) for f in "abcdefgh" for n in range(1,9)}
    meta = {k:e["fields"].get(k) is True for k in FIELDS[1:]} if isinstance(candidate,dict) else None
    return dict(strict_json=e.get("strict_json"),exact_match=e.get("fully_correct") is True,
                square_errors=sum(k in files for t in ("missing","extra","wrong_piece") for k in boards[t]) if boards else None,
                invalid_board_coordinates=sum(k not in files for k in boards["extra"]) if boards else None,
                metadata_correct=sum(meta.values()) if meta is not None else None,
                metadata_total=5 if meta is not None else None,
                details=e)

try:
    repo = spec["repo"]
    assert spec["quant"] == "nf4" and spec["backend"] == "hf"
    repo_cache = home / ".cache/huggingface/hub" / ("models--" + repo.replace("/","--"))
    assert (repo_cache / "refs/main").read_text().strip() == key["rev"]
    gpu_clear()
    begin = time.monotonic()
    if mode in ("fp32","probe-fp32"):
        q = transformers.BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float32,bnb_4bit_use_double_quant=True)
        tok = transformers.AutoTokenizer.from_pretrained(repo,local_files_only=True,trust_remote_code=False)
        if name == "Gemma 4 E4B":
            model = transformers.AutoModelForImageTextToText.from_pretrained(repo,local_files_only=True,trust_remote_code=False,
                    dtype=torch.float32,device_map="auto",quantization_config=q)
        else:
            model = transformers.AutoModelForCausalLM.from_pretrained(repo,local_files_only=True,trust_remote_code=False,
                    dtype=torch.float32,device_map="auto",quantization_config=q)
        assert not any(str(v) in ("cpu","disk") for v in getattr(model,"hf_device_map",{}).values())
        row["load_settings"] = {"weights":"NF4 double quant","compute":"FP32","dtype":"FP32","model_class":type(model).__name__}
    else:
        tok,model,_ = lab.engine_load(spec)
        row["load_settings"] = {"weights":"NF4 double quant","compute":"FP16","dtype":"FP16","model_class":type(model).__name__}
    row["load_seconds"] = time.monotonic() - begin
    user = prompt(case["fen"],5,"guided",design["examples"])
    formatted = tok.apply_chat_template([{"role":"user","content":user}],tokenize=False,add_generation_prompt=True)
    assert user in formatted
    historical = next(j["result"] for j in original["jobs"] if j["model"]==name and j["position_id"]==case["id"])
    if historical.get("formatted_prompt"):
        assert historical["user_prompt"]==user and historical["formatted_prompt"]==formatted, "Historical prompt mismatch"
        row["archived_template_match"] = True
    else:
        row["archived_template_match"] = None
    row.update(user_prompt=user,formatted_prompt=formatted)
    gpu_clear()
    data = tok(formatted,return_tensors="pt",add_special_tokens=False).to("cuda")
    ninput = data["input_ids"].shape[-1]
    ctx = int(model.config.get_text_config().max_position_embeddings)
    params = dict(do_sample=False,repetition_penalty=1.1,max_time=None,pad_token_id=tok.eos_token_id)
    params.update(max_new_tokens=16) if diagnostic else params.update(max_length=ctx,max_new_tokens=None)
    row["generation_parameters"] = params
    row["input_tokens"] = ninput
    print("GENERATING",name,case["id"],mode,"context",ctx,flush=True)
    begin = time.monotonic()
    if diagnostic:
        with torch.inference_mode():
            logits = model(**data, use_cache=False, logits_to_keep=1).logits[0,-1].float()
            g = model.generate(**data,**params)[0,ninput:].tolist()
        visible = tok.decode(g,skip_special_tokens=True)
        finite = float(torch.isfinite(logits).float().mean().item())
        row["probe"] = dict(finite_logits_fraction=finite,pad_only=bool(g) and all(t==tok.pad_token_id for t in g),
                            pad_token_id=tok.pad_token_id,tokens=g,visible_text=visible,
                            top_token=int(logits.argmax().item()),pass_probe=finite==1 and bool(visible.strip()))
        row["finish_reason"] = "diagnostic"
        row["output_tokens"] = len(g)
    else:
        with torch.inference_mode():
            g=model.generate(**data,streamer=Progress(),**params)[0,ninput:].tolist()
        eos_cfg = model.generation_config.eos_token_id
        valid_eos = set(eos_cfg if isinstance(eos_cfg,list) else [eos_cfg])
        valid_eos.update(tok.eos_token_id if isinstance(tok.eos_token_id,list) else [tok.eos_token_id])
        stop = ("eos" if g and g[-1] in valid_eos else
                "context_limit" if len(g)+ninput>=ctx else "unexpected_stop")
        raw=tok.decode(g,skip_special_tokens=False)
        visible=tok.decode(g,skip_special_tokens=True)
        eos = tok.eos_token_id if isinstance(tok.eos_token_id,list) else [tok.eos_token_id]
        clean=tok.decode(g[:-1] if g and g[-1] in eos else g,skip_special_tokens=False)
        if "<think>" not in clean and "</think>" not in clean:
            clean=visible
        if "</think>" in clean and "<think>" not in clean:
            clean="<think>"+clean
        reasoning,answer,split=split_reasoning(clean)
        row.update(finish_reason=stop,output_tokens=len(g),raw_response=raw,visible_response=visible,reasoning=reasoning,
                   final_response=answer,reasoning_separation=split,screening_score=scores(answer,stop=="eos"))
        allowed={"<|im_end|>","<|endoftext|>","<|eot_id|>","<|end_of_text|>","<end_of_turn>","<turn|>","<eos>",
                 "<｜end▁of▁sentence｜>"}
        tags={token.content for token in tok.added_tokens_decoder.values() if token.special and token.content in allowed}
        if answer is not None and tags and stop == "eos":
            pattern=r"(?:\s*(?:" + "|".join(re.escape(t) for t in sorted(tags)) + r"))+\s*\Z"
            control=re.search(pattern,answer)
            if control:
                payload=answer[:control.start()]
                row["special_token_diagnostic"]=dict(removed_suffix=control.group(),final_response=payload,score=scores(payload,True))
    row["elapsed_s"] = time.monotonic()-begin
except Exception as exc:
    row.update(finish_reason="error",error=str(exc),traceback=traceback.format_exc())
finally:
    report_result()
