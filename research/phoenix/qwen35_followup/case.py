import hashlib
import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TFM_GGUF_CTX="8192", PYTHONDONTWRITEBYTECODE="1")
home = Path.home()
sys.path[:0] = [str(home / "tfm-ai-lab"), str(home / "nemotron-fen-study-20261112")]
from core import FIELDS, evaluate, parse, prompt, reference, split_reasoning
from runner import gpu_clear
import lab
import torch

work = Path(__file__).parent
manifest = json.loads((work / "manifest.json").read_bytes())
index = int(sys.argv[1])
case = manifest["positions"][index - 1]
source_path = Path(os.environ.get("SCREENING_ARCHIVE", home / "fen-screening-20261113/results.json"))
source_bytes = source_path.read_bytes()
source_hash = hashlib.sha256(source_bytes).hexdigest()
raw_source = json.loads(source_bytes)
params = {"do_sample": False, "repetition_penalty": 1.1, "max_time": None, "max_new_tokens": None}
result = {"case_number": index, "position_id": case["id"], "fen": case["fen"], "reference": case["reference"],
          "source_sha256": source_hash, "parameters": params, "started_utc": datetime.now(timezone.utc).isoformat()}
target = work / f"case-{index}.json"

try:
    assert source_hash == manifest["source_sha256"]
    assert reference(case["fen"]) == case["reference"]
    m = next(m for m in lab.catalog() if m["name"] == "Qwen3.5 9B")
    assert (m["repo"], m["backend"], m["quant"]) == ("Qwen/Qwen3.5-9B", "hf", "nf4")
    cache = home / ".cache/huggingface/hub/models--Qwen--Qwen3.5-9B"
    revision = (cache / "refs/main").read_text().strip()
    assert revision == manifest["revision"]
    result["model"] = {k:m[k] for k in ("name", "repo", "backend", "quant")}
    result["revision"] = revision

    gpu_clear()
    tok, model, load_time = lab.engine_load(m)
    result["load_seconds"] = load_time
    result["torch_version"] = torch.__version__
    import transformers
    result["transformers_version"] = transformers.__version__

    design = raw_source["design"]
    assert (design["shots"],design["instruction"],design["temperature"]) == (5,"guided",0.0)
    user = prompt(case["fen"],5,"guided",design["examples"])
    formatted = tok.apply_chat_template([{"role":"user","content":user}],tokenize=False,add_generation_prompt=True)
    assert user in formatted
    historical = next(j["result"] for j in raw_source["jobs"] if j["model"] == "Qwen3.5 9B" and j["position_id"] == "validation:9955")
    historical_prompt = prompt(historical["fen"], 5, "guided", design["examples"])
    historical_formatted = tok.apply_chat_template([{"role":"user","content":historical_prompt}],tokenize=False,add_generation_prompt=True)
    assert historical_prompt == historical["user_prompt"], "Original prompt text mismatch"
    assert historical_formatted == historical["formatted_prompt"], "Original chat template mismatch"
    result["user_prompt"] = user
    result["formatted_prompt"] = formatted
    result["original_template_reproduced"] = True

    gpu_clear()
    start = time.monotonic()
    inputs = tok(formatted,return_tensors="pt",add_special_tokens=False).to("cuda")
    ninput = int(inputs["input_ids"].shape[-1])
    context = int(model.config.get_text_config().max_position_embeddings)
    if not 0 < ninput < context:
        raise ValueError(f"{ninput} input tokens exceed the model's {context}-token context")
    # Override the library's default length using only the model's context limit.
    params["max_length"] = context
    print(f"GENERATING {index} {case['id']} input={ninput} context={context}", flush=True)
    with torch.inference_mode():
        out = model.generate(**inputs,pad_token_id=tok.eos_token_id,**params)
    generated = out[0][ninput:]
    elapsed = time.monotonic() - start
    count = int(generated.shape[0])
    last = int(generated[-1]) if count else None
    eos = tok.eos_token_id if isinstance(tok.eos_token_id,list) else [tok.eos_token_id]
    model_eos = model.generation_config.eos_token_id
    model_eos = model_eos if isinstance(model_eos,list) else [model_eos]
    if last is not None and last in eos + model_eos:
        finish = "eos"
    elif ninput + count >= context:
        finish = "context_limit"
    else:
        finish = "unexpected_stop"
    raw = tok.decode(generated,skip_special_tokens=False)
    visible = tok.decode(generated,skip_special_tokens=True)
    clean = tok.decode(generated[:-1] if last is not None and last in eos else generated,skip_special_tokens=False)
    if "<think>" not in clean and "</think>" not in clean:
        clean = visible
    if "</think>" in clean and "<think>" not in clean:
        clean = "<think>" + clean
    reasoning, answer, mode = split_reasoning(clean)
    result.update(finish_reason=finish,elapsed_s=elapsed,input_tokens=ninput,output_tokens=count,
                  raw_response=raw,visible_response=visible,reasoning=reasoning,
                  reasoning_separation=mode,final_response=answer)
    ev = evaluate(answer,case["reference"],incomplete=finish!="eos")
    squares = {f+str(n) for f in "abcdefgh" for n in range(1,9)}
    stats = ev.get("board_metrics")
    parsed = parse(ev["canonical"]) if finish=="eos" and "canonical" in ev else None
    metadata = {k:(type(parsed.get(k)) is type(case["reference"][k]) and parsed.get(k)==case["reference"][k])
                for k in FIELDS[1:]} if type(parsed) is dict else None
    result.update(evaluation=ev,strict_json=ev.get("strict_json") is True,
                  strict_exact=ev.get("fully_correct") is True,
                  square_errors=sum(k in squares for key in ("missing","extra","wrong_piece") for k in stats[key]) if stats else None,
                  invalid_board_coordinates=sum(k not in squares for k in stats["extra"]) if stats else None,
                  metadata_fields=metadata,metadata_correct=sum(metadata.values()) if metadata is not None else None,
                  metadata_total=5 if metadata is not None else None)
except Exception as exc:
    result.update(finish_reason="error",error=str(exc),traceback=traceback.format_exc())
finally:
    result["ended_utc"] = datetime.now(timezone.utc).isoformat()
    temporary = target.with_suffix(".tmp")
    with temporary.open("x", encoding="utf-8") as file:
        json.dump(result,file,ensure_ascii=False,indent=2)
    if target.exists():
        raise FileExistsError(target)
    temporary.rename(target)
    print(f"CASE {index} {case['id']} {result.get('finish_reason')} {result.get('output_tokens','-')}", flush=True)
