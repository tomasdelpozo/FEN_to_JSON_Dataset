"""Five zero-shot paired evaluations for each extra model; shared inference ledger."""
import fcntl,json,sqlite3,sys,time,traceback,urllib.request,os,gc
from pathlib import Path
import run_pilot as base
ROOT=Path(__file__).resolve().parent;OLD=Path.home()/'fen-json-rag-20261120';positions=base.D['positions'];os.environ['TFM_GGUF_CTX']='8192'
CONDITIONS=[('Qwen2.5 3B','qwen3b_sin'),('Nemotron 3.5 Bolt E4B','nemotron_sin')]
with (OLD/'runner.lock').open('a') as lk:
 fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB);db=sqlite3.connect(OLD/'results.sqlite3',timeout=30);db.execute('PRAGMA synchronous=FULL')
 for modelname,condition in CONDITIONS:
  for p in positions:db.execute('INSERT OR IGNORE INTO jobs(id,model,condition,position,state) VALUES(?,?,?,?,?)',(f'extramodel|{condition}|{p["id"]}',modelname,condition,p['id'],'pending'))
 db.commit()
 if db.execute("select count(*) from jobs where id like 'extramodel|%' and state='reserved'").fetchone()[0]:raise RuntimeError('Interrupted extra-model request requires manual inspection')
 for modelname,condition in CONDITIONS:
  model=next(x for x in base.lab.catalog() if x['name']==modelname)
  jobs=[p for p in positions if db.execute('select state from jobs where id=?',(f'extramodel|{condition}|{p["id"]}',)).fetchone()[0]=='pending']
  if not jobs:continue
  base.guard.gpu_clear()
  if not base.lab.cached(model['repo']):print('LOAD_FAILED',modelname,'model weights not cached',flush=True);continue
  try:tok,instance,loadtime=base.lab.engine_load(model);base.lab._ACTIVE.update(repo=model['repo'],loaded=(tok,instance,loadtime))
  except Exception as e:print('LOAD_FAILED',modelname,repr(e),flush=True);continue
  try:
   for p in jobs:
    id=f'extramodel|{condition}|{p["id"]}';base.guard.gpu_clear();q=base.prompt(p,0);messages=[{'role':'user','content':q}]
    if model['backend']=='hf':
     import torch
     formatted=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True);inputs=tok(formatted,return_tensors='pt',add_special_tokens=False).to('cuda');n=int(inputs['input_ids'].shape[-1])
     if n+2048>instance.config.max_position_embeddings:raise RuntimeError('Context overflow')
    else:n=None
    cache=Path.home()/'.cache/huggingface/hub'/('models--'+model['repo'].replace('/','--'));ref=cache/'refs/main';revision=ref.read_text().strip() if ref.exists() else None
    request={'fen':p['fen'],'position':p['id'],'validation_id':p['source_id'],'pieces':p['pieces'],'reference':p['reference'],'model':model,'model_revision':revision,'condition':condition,'k':0,'prompt':q,'retrieved_example_ids':[],'retrieval_seconds':0.0,'input_tokens':n,'temperature':0,'max_new_tokens':2048,'load_seconds':loadtime}
    db.execute('BEGIN IMMEDIATE');used=db.execute("select count(*) from jobs where state!='pending'").fetchone()[0]
    if used>=200:db.rollback();raise RuntimeError('200-request budget exhausted')
    if db.execute("update jobs set state='reserved',request_json=? where id=? and state='pending'",(json.dumps(request),id)).rowcount!=1:db.rollback();raise RuntimeError('duplicate reservation')
    db.commit();print('START',modelname,p['id'],f'budget={used+1}/200',flush=True);start=time.monotonic()
    try:
     if model['backend']=='hf':
      import torch
      torch.cuda.reset_peak_memory_stats()
      with torch.inference_mode():out=instance.generate(**inputs,max_new_tokens=2048,do_sample=False,repetition_penalty=1.0,pad_token_id=tok.eos_token_id,max_time=600)
      generated=out[0][n:];raw=tok.decode(generated,skip_special_tokens=True);tokens=len(generated);reason=None;elapsed=time.monotonic()-start;potential_limit=tokens>=2048 or elapsed>=599
     else:
      payload={'model':'local','messages':messages,'stream':False,'max_tokens':2048,'temperature':0,'seed':20261120,'top_p':1,'top_k':1,'repeat_penalty':1.0}
      request_http=urllib.request.Request(instance.url+'/v1/chat/completions',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json','Authorization':'Bearer '+instance.token})
      with urllib.request.urlopen(request_http,timeout=900) as response:data=json.loads(response.read())
      choice=data['choices'][0];msg=choice['message'];raw=msg.get('content') or '';reason=msg.get('reasoning_content');usage=data.get('usage') or {};n=usage.get('prompt_tokens');tokens=usage.get('completion_tokens');elapsed=time.monotonic()-start;potential_limit=choice.get('finish_reason')=='length'
     try:v=base.parse(raw);json_ok=True
     except (ValueError,TypeError):v=None;json_ok=False
     strict=base.score(v,p['reference']);relaxed=base.evaluate(raw,p['reference']);result={'raw_output':raw,'reasoning_content':reason,'strict_json':json_ok,'parsed_json':v,'evaluation':strict,'relaxed_extracted_json':relaxed['json_extracted'],'relaxed_schema':relaxed['schema_correct'],'relaxed_exact':relaxed['semantic_correct'],'metrics':{'seconds':elapsed,'output_tokens':tokens,'input_tokens':n,'time_or_output_limit_possible':potential_limit},'error':None};newstate='completed'
    except Exception as e:result={'error':repr(e),'traceback':traceback.format_exc(),'metrics':{'seconds':time.monotonic()-start}};newstate='failed'
    db.execute('update jobs set state=?,result_json=? where id=?',(newstate,json.dumps(result,ensure_ascii=False),id));db.commit();print('RESULT',modelname,p['id'],f'state={newstate}',f'exact={result.get("evaluation",{}).get("exact_match")}',f'relaxed_exact={result.get("relaxed_exact")}',f'schema={result.get("relaxed_schema")}',f'seconds={result["metrics"]["seconds"]:.1f}',f'error={result.get("error")}',flush=True)
    if newstate=='failed':print('MODEL_STOPPED_AFTER_ERROR',modelname,flush=True);break
    if model['backend']=='hf':del inputs,out,generated;torch.cuda.empty_cache()
  finally:
   base.lab.release_active();del instance,tok;gc.collect()
   try:
    import torch
    torch.cuda.empty_cache()
   except Exception:pass
 db.close()
print('EXTRA_MODELS_FINISHED',flush=True)
