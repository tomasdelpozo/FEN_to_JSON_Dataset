"""Paired no-examples and fixed-five controls; shared atomic request ledger."""
import fcntl,json,sqlite3,sys,time,traceback
from pathlib import Path
import run_pilot as base
ROOT=Path(__file__).resolve().parent;OLD=Path.home()/'fen-json-rag-20261120';D=base.D;model=base.model;fixed=json.loads((ROOT/'control_fixed_examples.json').read_text())['examples']
with (OLD/'runner.lock').open('a') as lk:
 fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB);db=sqlite3.connect(OLD/'results.sqlite3',timeout=30);db.execute('PRAGMA synchronous=FULL')
 for condition,k in [('sin_rag',0),('fijos_5',5)]:
  for p in D['positions']:db.execute('INSERT OR IGNORE INTO jobs(id,model,condition,position,state) VALUES(?,?,?,?,?)',(f'control25|{condition}|{p["id"]}',model['name'],condition,p['id'],'pending'))
 db.commit()
 if db.execute("select count(*) from jobs where id like 'control25|%' and state='reserved'").fetchone()[0]:raise RuntimeError('Interrupted control request requires inspection')
 base.guard.gpu_clear();tok,instance,loadtime=base.lab.engine_load(model);base.lab._ACTIVE.update(repo=model['repo'],loaded=(tok,instance,loadtime));import torch
 try:
  for condition,k in [('sin_rag',0),('fijos_5',5)]:
   for p in D['positions']:
    id=f'control25|{condition}|{p["id"]}'
    if db.execute('select state from jobs where id=?',(id,)).fetchone()[0]!='pending':continue
    base.guard.gpu_clear();q=base.prompt({**p,'examples':fixed},k);formatted=tok.apply_chat_template([{'role':'user','content':q}],tokenize=False,add_generation_prompt=True);inputs=tok(formatted,return_tensors='pt',add_special_tokens=False).to('cuda');n=int(inputs['input_ids'].shape[-1])
    if n+2048>instance.config.max_position_embeddings:raise RuntimeError('Prompt exceeds context')
    request={'fen':p['fen'],'position':p['id'],'validation_id':p['source_id'],'pieces':p['pieces'],'reference':p['reference'],'model':model,'condition':condition,'k':k,'prompt':q,'retrieved_example_ids':[e['source_id'] for e in fixed[:k]],'retrieval_seconds':0.0,'input_tokens':n,'temperature':0,'max_new_tokens':2048,'load_seconds':loadtime}
    db.execute('BEGIN IMMEDIATE');used=db.execute("select count(*) from jobs where state!='pending'").fetchone()[0]
    if used>=200:db.rollback();raise RuntimeError('200-request budget exhausted')
    if db.execute("update jobs set state='reserved',request_json=? where id=? and state='pending'",(json.dumps(request),id)).rowcount!=1:db.rollback();raise RuntimeError('duplicate reservation')
    db.commit();print('START',condition,p['id'],f'input_tokens={n}',f'budget={used+1}/200',flush=True);start=time.monotonic();torch.cuda.reset_peak_memory_stats()
    try:
     with torch.inference_mode():out=instance.generate(**inputs,max_new_tokens=2048,do_sample=False,repetition_penalty=1.0,pad_token_id=tok.eos_token_id,max_time=600)
     generated=out[0][n:];raw=tok.decode(generated,skip_special_tokens=True)
     try:v=base.parse(raw);json_ok=True
     except (ValueError,TypeError):v=None;json_ok=False
     strict=base.score(v,p['reference']);relaxed=base.evaluate(raw,p['reference']);elapsed=time.monotonic()-start
     result={'raw_output':raw,'strict_json':json_ok,'parsed_json':v,'evaluation':strict,'relaxed_extracted_json':relaxed['json_extracted'],'relaxed_schema':relaxed['schema_correct'],'relaxed_exact':relaxed['semantic_correct'],'metrics':{'seconds':elapsed,'output_tokens':len(generated),'gpu_peak_allocated_gib':round(torch.cuda.max_memory_allocated()/1024**3,3),'input_tokens':n,'time_or_output_limit_possible':len(generated)>=2048 or elapsed>=599},'error':None};newstate='completed'
    except Exception as e:result={'error':repr(e),'traceback':traceback.format_exc(),'metrics':{'seconds':time.monotonic()-start}};newstate='failed'
    db.execute('update jobs set state=?,result_json=? where id=?',(newstate,json.dumps(result,ensure_ascii=False),id));db.commit();print('RESULT',condition,p['id'],f'state={newstate}',f'estricta={result.get("evaluation",{}).get("exact_match")}',f'extraida={result.get("relaxed_exact")}',f'esquema={result.get("relaxed_schema")}',f'segundos={result["metrics"]["seconds"]:.1f}',f'error={result.get("error")}',flush=True)
    if newstate=='failed':raise RuntimeError('Control failed, preserving ledger')
    del inputs,out,generated;torch.cuda.empty_cache()
 finally:base.lab.release_active();db.close()
print('CONTROLES_COMPLETADOS',flush=True)
