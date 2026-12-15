"""Resume-safe pilot runner. Uses only locally cached model and a private server."""
import argparse,collections,datetime,fcntl,hashlib,json,os,signal,sqlite3,subprocess,sys,threading,time,urllib.error,urllib.request
from pathlib import Path
sys.path.insert(0,str(Path.home()/'tfm-ai-lab'))
import lab
from core import prompt,evaluate,split_reasoning
from gate import validate

def gpu_clear():
 import pynvml as n
 try:
  n.nvmlInit();h=n.nvmlDeviceGetHandleByIndex(0)
  for item in n.nvmlDeviceGetComputeRunningProcesses(h):
   try:uid=os.stat('/proc/'+str(item.pid)).st_uid
   except FileNotFoundError:continue
   if uid!=os.getuid():raise RuntimeError('GPU occupied by a compute process of another user')
  mem=n.nvmlDeviceGetMemoryInfo(h)
  if mem.free<384*1024**2:raise RuntimeError('GPU free VRAM below 384 MiB')
 finally:
  try:n.nvmlShutdown()
  except Exception:pass

def req(model,path,payload=None):
 headers={'Authorization':'Bearer '+model.token}
 if payload is not None:headers['Content-Type']='application/json'
 request=urllib.request.Request(model.url+path,data=None if payload is None else json.dumps(payload,ensure_ascii=False).encode(),headers=headers)
 with urllib.request.urlopen(request,timeout=60) as r:return json.loads(r.read().decode())

def sample(stop,model,records):
 import pynvml as n
 try:n.nvmlInit();h=n.nvmlDeviceGetHandleByIndex(0)
 except Exception:n=h=None
 try:
  import psutil;proc=psutil.Process(model.proc.pid)
 except Exception:proc=None
 while not stop.is_set():
  entry={'t':time.monotonic()}
  if h is not None:
   try:
    entry.update(gpu_mem_bytes=n.nvmlDeviceGetMemoryInfo(h).used,gpu_util=n.nvmlDeviceGetUtilizationRates(h).gpu,power_w=n.nvmlDeviceGetPowerUsage(h)/1000)
   except Exception:pass
  if proc:
   try:entry['server_rss_bytes']=proc.memory_info().rss
   except Exception:pass
  records.append(entry);stop.wait(.5)
 if n:
  try:n.nvmlShutdown()
  except Exception:pass

def run_one(model,cfg,pos,job):
 pid,temp,shots,instruction,repetition,seed=job
 user=prompt(pos['fen'],shots,instruction,cfg['examples']);messages=[{'role':'user','content':user}]
 prepared=req(model,'/apply-template',{'messages':messages})['prompt']
 if user not in prepared:raise RuntimeError('Prompt did not survive chat template verbatim')
 input_tokens=len(req(model,'/tokenize',{'content':prepared,'add_special':True,'parse_special':True})['tokens'])
 if input_tokens+cfg['max_output_tokens']>model.ctx:raise RuntimeError(f'Context insufficient: {input_tokens}+{cfg["max_output_tokens"]}>{model.ctx}')
 params={**cfg['sampling'],'temperature':temp,'seed':seed,'n_predict':cfg['max_output_tokens'],'stream':True,'return_tokens':True,'prompt':prepared}
 start=time.monotonic();stop=threading.Event();samples=[];monitor=threading.Thread(target=sample,args=(stop,model,samples),daemon=True);monitor.start()
 aborted=threading.Event();abort_reason=[]
 def watch():
  while not stop.wait(2):
   try:gpu_clear()
   except Exception as e:
    aborted.set();abort_reason.append(str(e));model.close();return
 watcher=threading.Thread(target=watch,daemon=True);watcher.start();chunks=[];final={};error=None
 try:
  request=urllib.request.Request(model.url+'/completion',data=json.dumps(params,ensure_ascii=False).encode(),headers={'Content-Type':'application/json','Authorization':'Bearer '+model.token})
  with urllib.request.urlopen(request,timeout=300) as response:
   for line in response:
    if not line.startswith(b'data: '):continue
    raw=line[6:].strip()
    if raw==b'[DONE]':break
    item=json.loads(raw)
    if item.get('error'):raise RuntimeError(str(item['error']))
    if item.get('content'):chunks.append(item['content'])
    if item.get('stop'):final=item
 except Exception as e:error=repr(e)
 finally:stop.set();monitor.join(timeout=3);watcher.join(timeout=3)
 elapsed=time.monotonic()-start;raw=''.join(chunks);reason,answer,reason_mode=split_reasoning(raw)
 if error or aborted.is_set():finish='interrupted' if aborted.is_set() else 'error'
 else:finish=final.get('stop_type','unknown')
 ev=evaluate(answer,pos['reference'],incomplete=finish in ('limit','error','interrupted','unknown'))
 power=[x for x in samples if 'power_w' in x]
 energy=sum((b['t']-a['t'])*(a['power_w']+b['power_w'])/7200 for a,b in zip(power,power[1:])) if len(power)>1 else None
 timing=final.get('timings') or {}
 return {'position_id':pid,'fen':pos['fen'],'reference':pos['reference'],'difficulty':pos['difficulty'],'temperature':temp,'shots':shots,'instruction':instruction,'repetition':repetition,'seed':seed,'user_prompt':user,'formatted_prompt':prepared,'prompt_verified_contiguous':True,'preflight_input_tokens':input_tokens,'sent_parameters':{k:v for k,v in params.items() if k!='prompt'},'server_generation_settings':final.get('generation_settings'),'server_timings':timing,'raw_response':raw,'reasoning':reason,'reasoning_separation':reason_mode,'final_response':answer,'finish_reason':finish,'error':error or (abort_reason[0] if abort_reason else None),'evaluation':ev,'metrics':{'elapsed_s':elapsed,'input_tokens':final.get('tokens_evaluated',timing.get('prompt_n')),'output_tokens':final.get('tokens_predicted',timing.get('predicted_n')),'tokens_per_s':timing.get('predicted_per_second'),'device_vram_peak_gib':max((x.get('gpu_mem_bytes',0) for x in samples),default=0)/1024**3 if samples else None,'server_ram_peak_gib':max((x.get('server_rss_bytes',0) for x in samples),default=0)/1024**3 if samples else None,'device_power_average_w':sum(x['power_w'] for x in power)/len(power) if power else None,'device_energy_est_wh':energy},'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}

def main():
 ap=argparse.ArgumentParser();ap.add_argument('directory');ap.add_argument('--max-runs',type=int,default=0);ap.add_argument('--retry-interrupted',action='store_true');args=ap.parse_args()
 out=Path(args.directory);lock=(out/'.runner.lock').open('a');
 try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError:raise RuntimeError('Another runner is already active for this study')
 (out/'runner.pid').write_text(str(os.getpid()),encoding='ascii')
 cfg=json.loads((out/'config.json').read_text());db=sqlite3.connect(out/'study.sqlite3');db.execute('PRAGMA busy_timeout=10000')
 # An interrupted process may have reached the server: keep it distinct and require explicit retry.
 db.execute("UPDATE runs SET status='interrupted' WHERE status='running'");db.commit()
 if args.retry_interrupted:db.execute("UPDATE runs SET status='pending' WHERE status='interrupted'");db.commit()
 pending=db.execute("SELECT id,position_id,temperature,shots,instruction,repetition,seed FROM runs WHERE status='pending' ORDER BY rowid").fetchall()
 if not pending:print('No pending study runs.');return
 # Reject changed model weights or backend on resume; never download replacements.
 cache=Path.home()/'.cache/huggingface/hub'/('models--'+cfg['model']['repo'].replace('/','--'))
 revision=(cache/'refs/main').read_text().strip()
 if revision!=cfg['model']['revision']:raise RuntimeError('Cached model revision changed; refusing to mix versions')
 model_file=cache/'snapshots'/revision/cfg['model']['filename'];digest=hashlib.sha256()
 with model_file.open('rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''):digest.update(block)
 if digest.hexdigest()!=cfg['model']['file_sha256']:raise RuntimeError('Model file SHA-256 changed; refusing to continue')
 binary=Path.home()/'llama.cpp/build-cuda/bin/llama-server';env=os.environ.copy();env['LD_LIBRARY_PATH']=str(Path.home()/'cuda-11.8/lib64')+(':'+env['LD_LIBRARY_PATH'] if env.get('LD_LIBRARY_PATH') else '')
 version=subprocess.run([str(binary),'--version'],text=True,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,check=True).stdout.strip()
 if version!=cfg['model']['server_version']:raise RuntimeError('llama-server version changed; refusing to mix backends')
 try:gpu_clear()
 except Exception as e:print('PAUSED before model load:',str(e));return
 m=next(x for x in lab.catalog() if x['repo']==cfg['model']['repo'] and x['backend']=='gguf')
 if not lab.cached(m['repo']):raise RuntimeError('Model not cached; no download')
 os.environ['TFM_GGUF_CTX']=str(cfg['context']);t=time.monotonic();tok,model,load=lab.engine_load(m);lab._ACTIVE.update(repo=m['repo'],loaded=(tok,model,load))
 with (out/'load_events.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps({'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'load_s':load})+'\n')
 print('Model loaded',load,'seconds; pending',len(pending),flush=True)
 stop_requested=[False]
 def interrupted(signum,frame):stop_requested[0]=True
 signal.signal(signal.SIGINT,interrupted);signal.signal(signal.SIGTERM,interrupted)
 count=0;positions={x['id']:x for x in cfg['positions']}
 try:
  props=req(model,'/props');(out/'server_properties.json').write_text(json.dumps(props,indent=2,ensure_ascii=False),encoding='utf8')
  for row in pending:
   if stop_requested[0] or (args.max_runs and count>=args.max_runs):break
   try:gpu_clear()
   except Exception as e:print('PAUSED:',str(e),flush=True);break
   rid,pid,temp,shots,instruction,repeat,seed=row
   if 'validation_check_ids' in cfg and rid not in cfg['validation_check_ids']:
    gate=validate(out);(out/'initial_check.json').write_text(json.dumps(gate,indent=2),encoding='utf8')
    if gate['status']!='passed':print('PAUSED: initial validation',gate,flush=True);break
   db.execute("UPDATE runs SET status='running' WHERE id=?",(rid,));db.commit()
   try:data=run_one(model,cfg,positions[pid],(pid,temp,shots,instruction,repeat,seed))
   except BaseException as e:data={'error':repr(e),'finish_reason':'error'}
   state='completed' if data.get('finish_reason') in ('eos','word','limit') else 'interrupted'
   db.execute('UPDATE runs SET status=?,data=? WHERE id=?',(state,json.dumps(data,ensure_ascii=False),rid));db.commit();count+=1
   done,total=db.execute("SELECT sum(status='completed'),count(*) FROM runs").fetchone();times=[]
   for (j,) in db.execute("SELECT data FROM runs WHERE status='completed'"):
    try:times.append(json.loads(j)['metrics']['elapsed_s'])
    except Exception:pass
   eta=(sum(times)/len(times)*(total-done)) if times else 0
   print(f"{done}/{total}; {pid} t={temp} shots={shots} {instruction} rep={repeat}; finish={data.get('finish_reason')}; ETA {eta/60:.1f} min",flush=True)
   if state=='interrupted':print('PAUSED after error/interruption; partial output saved.',flush=True);break
   if 'validation_check_ids' in cfg and rid in cfg['validation_check_ids']:
    gate=validate(out);(out/'initial_check.json').write_text(json.dumps(gate,indent=2),encoding='utf8')
    if gate['status']=='failed':print('PAUSED: initial validation',gate,flush=True);break
    if gate['status']=='passed':print('Initial 16 checks passed; continuing automatically.',flush=True)
 finally:
  lab.release_active();db.close()
  (out/'runner.pid').unlink(missing_ok=True)
 print('Pilot runner stopped safely.',flush=True)
if __name__=='__main__':main()
