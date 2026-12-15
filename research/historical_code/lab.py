#!/usr/bin/env python3
"""TFM AI Lab: terminal-only local model laboratory. No remote execution or telemetry."""
import csv, gc, json, os, shutil, sqlite3, sys, time, uuid, threading, queue, subprocess, contextlib, urllib.request, urllib.error, atexit
from pathlib import Path
from datetime import datetime, timezone
ROOT=Path(__file__).resolve().parent
DATA=Path(os.environ.get('TFM_LAB_DATA',str(Path.home()/'.local/share/tfm-ai-lab')))
DATA.mkdir(parents=True,exist_ok=True)
CAT=DATA/'catalog.json'
if not CAT.exists(): shutil.copy2(ROOT/'catalog.json',CAT)
DB=DATA/'lab.sqlite3'
_ACTIVE={'repo':None,'loaded':None}
conn=sqlite3.connect(DB)
conn.execute('PRAGMA journal_mode=WAL')
conn.executescript('''CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY, created TEXT, kind TEXT, model TEXT, repo TEXT, backend TEXT, quant TEXT, prompt TEXT, answer TEXT, metrics TEXT, config TEXT, score REAL, note TEXT, group_id TEXT, error TEXT);
CREATE TABLE IF NOT EXISTS conversations(id TEXT PRIMARY KEY, created TEXT, model TEXT, messages TEXT);''')
conn.commit()
try:
 from rich.console import Console
 from rich.table import Table
 console=Console()
except ImportError:
 console=None
try: import psutil
except ImportError: psutil=None

def say(s=''):
 if console: console.print(s,markup=False)
 else: print(s)
def ask(s):
 try:
  return input(s).strip()
 except UnicodeDecodeError:
  print('Error de codificación en la entrada. Vuelve a escribir o pegar el mensaje.')
  return ''

def multiline_prompt(label='Pregunta'):
 """One-line by default; /multi starts a multiline block, /end terminates."""
 first=ask(label+' (una línea, o /multi para varias): ')
 if first!='/multi':return first
 say('Pega el texto completo. Escribe /end en una línea independiente para terminar.')
 lines=[]
 while True:
  line=input()
  if line.strip()=='/end':break
  lines.append(line)
 return '\n'.join(lines).strip()

# TFM_LAB_V13
def catalog(): return json.loads(CAT.read_text())
def save_catalog(c): CAT.write_text(json.dumps(c,ensure_ascii=False,indent=2))
def timestamp(): return datetime.now(timezone.utc).isoformat()
def gb(x): return round(x/(1024**3),2)
def nvml():
 try:
  import pynvml as n
  n.nvmlInit(); h=n.nvmlDeviceGetHandleByIndex(0)
  return n,h
 except Exception: return None,None

def resources():
 d={'disk_free_gib':gb(shutil.disk_usage(DATA).free)}
 if psutil:
  d.update(ram_available_gib=gb(psutil.virtual_memory().available),cpu_percent=psutil.cpu_percent(interval=.15))
 n,h=nvml()
 if n:
  try:
   m=n.nvmlDeviceGetMemoryInfo(h)
   d.update(gpu_name=n.nvmlDeviceGetName(h).decode() if isinstance(n.nvmlDeviceGetName(h),bytes) else n.nvmlDeviceGetName(h),vram_used_gib=gb(m.used),vram_free_gib=gb(m.free),vram_total_gib=gb(m.total),gpu_util_percent=n.nvmlDeviceGetUtilizationRates(h).gpu)
  except Exception: pass
 return d

def cached(repo):
 try:
  from huggingface_hub import try_to_load_from_cache
  # Use cached repo snapshot listing, not an unreliable single file probe.
  p=Path.home()/'.cache/huggingface/hub'/('models--'+repo.replace('/','--'))/'snapshots'
  return p.exists() and any(p.iterdir())
 except Exception: return False

def list_models():
 c=catalog();say('\nMODELOS ("HF"=Transformers; "GGUF"=llama.cpp)')
 for i,m in enumerate(c,1):
  status='caché detectada' if cached(m['repo']) else 'pendiente'
  say(f"{i:2}. {m['name']:<29} {m['backend']:<5} {m['quant']:<5} {status}")
 return c

def choose(c=None):
 c=c or list_models()
 try:
  n=int(ask('Número (0 cancelar): '))
  return c[n-1] if 1<=n<=len(c) else None
 except ValueError:return None

def download(m):
 if not m:return
 r=resources();say(f"Disco libre: {r['disk_free_gib']} GiB. Modelo: {m['repo']}")
 if r['disk_free_gib']<12:
  say('Espacio bajo (<12 GiB): descarga bloqueada por seguridad.');return
 if ask('¿Descargar pesos completos? Puede ocupar muchos GB [s/N]: ').lower()!='s':return
 try:
  from huggingface_hub import snapshot_download
  patterns=['*.gguf'] if m['backend']=='gguf' else ['*.safetensors','*.safetensors.index.json','*.json','*.model','*.tiktoken','tokenizer.*','vocab.*','merges.txt','*.py']
  path=snapshot_download(repo_id=m['repo'],local_files_only=False,allow_patterns=patterns)
  say('Descargado en '+path)
 except Exception as e: say('Descarga fallida: '+str(e))

class ManagedGGUFServer:
 """Owns one loopback llama-server process; never attaches to someone else's server."""
 def __init__(self,model_path):
  import socket, secrets, tempfile
  exe=Path.home()/'llama.cpp/build-cuda/bin/llama-server'
  if not exe.is_file():raise RuntimeError('No existe llama-server: '+str(exe))
  self.ctx=int(os.environ.get('TFM_GGUF_CTX','4096'))
  if not 256<=self.ctx<=16384:raise RuntimeError('TFM_GGUF_CTX fuera de rango.')
  self.token=secrets.token_urlsafe(32)
  self.proc=None
  self._key=None
  self._log=None
  with socket.socket() as sock:
   sock.bind(('127.0.0.1',0))
   port=sock.getsockname()[1]
  self.url=f'http://127.0.0.1:{port}'
  try:
   with tempfile.NamedTemporaryFile(mode='w',prefix='tfm-gguf-key-',dir=DATA,delete=False) as f:
    self._key=Path(f.name)
    os.chmod(self._key,0o600)
    f.write(self.token+'\n')
   self._log=open(DATA/'llama-server.log','ab',buffering=0)
   args=[str(exe),'--model',str(model_path),'--host','127.0.0.1',
         '--port',str(port),'--ctx-size',str(self.ctx),'--gpu-layers','99',
         '--api-key-file',str(self._key),'--parallel','1']
   env=os.environ.copy()
   cuda_lib=Path.home()/'cuda-11.8/lib64'
   if cuda_lib.is_dir():env['LD_LIBRARY_PATH']=str(cuda_lib)+((':'+env['LD_LIBRARY_PATH']) if env.get('LD_LIBRARY_PATH') else '')
   self.proc=subprocess.Popen(args,stdin=subprocess.DEVNULL,stdout=self._log,stderr=subprocess.STDOUT,env=env)
   deadline=time.monotonic()+120
   while time.monotonic()<deadline:
    if self.proc.poll() is not None:
     raise RuntimeError('llama-server terminó durante la carga. Consulta '+str(DATA/'llama-server.log'))
    try:
     req=urllib.request.Request(self.url+'/health',headers={'Authorization':'Bearer '+self.token})
     with urllib.request.urlopen(req,timeout=2) as resp:
      status=json.loads(resp.read().decode('utf-8')).get('status','')
      if status=='ok':return
    except (urllib.error.URLError,TimeoutError,ValueError):pass
    time.sleep(.5)
   raise RuntimeError('Tiempo de espera agotado al cargar GGUF. Consulta '+str(DATA/'llama-server.log'))
  except BaseException:
   self.close()
   raise
 def close(self):
  if self.proc is not None and self.proc.poll() is None:
   self.proc.terminate()
   try:self.proc.wait(timeout=10)
   except subprocess.TimeoutExpired:
    self.proc.kill();self.proc.wait(timeout=5)
  self.proc=None
  if self._log is not None:self._log.close();self._log=None
  if self._key is not None:
   self._key.unlink(missing_ok=True);self._key=None

def engine_load(m):
 if m['backend']=='gguf':
  from huggingface_hub import snapshot_download
  snap=Path(snapshot_download(repo_id=m['repo'],local_files_only=True,allow_patterns=['*.gguf']))
  files=sorted(snap.rglob('*.gguf'))
  if not files:raise RuntimeError('No hay archivo GGUF completo en la caché.')
  wanted=m.get('gguf_file')
  if wanted:
   files=[f for f in files if f.name==wanted]
   if not files:raise RuntimeError('No se encontró gguf_file en la caché.')
  elif len(files)>1:
   q4=[f for f in files if 'Q4_K_M' in f.name.upper()]
   if len(q4)==1:files=q4
   else:raise RuntimeError('Hay varios GGUF: especifica gguf_file en el catálogo.')
  r=resources()
  required=files[0].stat().st_size/(1024**3)+1.0
  if r.get('vram_free_gib',0)<required+0.35:
   raise RuntimeError(f"GPU ocupada o VRAM insuficiente: se estiman {required:.2f} GiB más margen, libres {r.get('vram_free_gib','N/D')} GiB.")
  t=time.monotonic()
  model=ManagedGGUFServer(files[0])
  return None,model,round(time.monotonic()-t,3)
 import torch
 from transformers import AutoTokenizer,AutoModelForCausalLM,BitsAndBytesConfig
 r=resources()
 if 'vram_free_gib' not in r:raise RuntimeError('No se detecta GPU NVIDIA: se bloquea la carga automática para proteger RAM.')
 est=m['size']*(.7 if m['quant']=='nf4' else 2.15)+1.2
 if est>r['vram_free_gib']-.35:
  raise RuntimeError(f"VRAM insuficiente estimada: {est:.1f} GiB requeridos, {r['vram_free_gib']:.1f} GiB libres. Otro usuario puede estar usando la GPU.")
 kw={'torch_dtype':torch.float16,'device_map':'auto','local_files_only':True,'trust_remote_code':False}
 if m['quant']=='nf4':
  kw['quantization_config']=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.float16,bnb_4bit_use_double_quant=True)
 start=time.monotonic()
 tok=AutoTokenizer.from_pretrained(m['repo'],local_files_only=True,trust_remote_code=False)
 model=AutoModelForCausalLM.from_pretrained(m['repo'],**kw)
 if not hasattr(model,'hf_device_map') and m['quant']=='fp16':model=model.cuda()
 if hasattr(model,'hf_device_map') and any(str(v)=='cpu' or str(v)=='disk' for v in model.hf_device_map.values()):
  del model;gc.collect();torch.cuda.empty_cache();raise RuntimeError('Modelo parcialmente descargado a CPU/disco: ejecución bloqueada para evitar lentitud extrema.')
 return tok,model,round(time.monotonic()-start,3)

def unload(model):
 try:
  del model;gc.collect()
  import torch
  if torch.cuda.is_available():torch.cuda.empty_cache()
 except Exception:pass

def sample_resources(stop,records):
 n,h=nvml()
 while not stop.is_set():
  x={'t':time.monotonic()}
  if psutil:
   p=psutil.Process();x['rss_gib']=gb(p.memory_info().rss);x['cpu_percent']=psutil.cpu_percent(interval=None)
  if n:
   try:
    x['gpu_mem_gib']=gb(n.nvmlDeviceGetMemoryInfo(h).used)
    x['gpu_util']=n.nvmlDeviceGetUtilizationRates(h).gpu
    x['power_w']=n.nvmlDeviceGetPowerUsage(h)/1000
   except Exception:pass
  records.append(x);stop.wait(.25)

def release_active():
 loaded=_ACTIVE.get('loaded')
 _ACTIVE['loaded']=None;_ACTIVE['repo']=None
 if loaded is not None:
  tok,model,_=loaded
  if hasattr(model,'close'):
   with contextlib.suppress(Exception):model.close()
  del model,tok,loaded
  gc.collect()
  with contextlib.suppress(Exception):
   import torch
   if torch.cuda.is_available():torch.cuda.empty_cache()

def generate_gguf(m,model,messages,settings):
 if settings['context']>model.ctx:
  raise RuntimeError(f'Este GGUF se cargó con contexto {model.ctx}. Usa /context {model.ctx} o reinicia con TFM_GGUF_CTX.')
 stop=threading.Event();samples=[]
 sampler=threading.Thread(target=sample_resources,args=(stop,samples),daemon=True)
 sampler.start();t0=time.monotonic();first=None;parts=[];reasoning_parts=[];usage={};timings={};finish_reason=None
 try:
  payload={'model':'local','messages':messages,'stream':True,'max_tokens':settings['tokens'],
           'temperature':settings['temp'],'stream_options':{'include_usage':True}}
  if settings.get('seed') is not None:payload['seed']=settings['seed']
  req=urllib.request.Request(model.url+'/v1/chat/completions',
       data=json.dumps(payload).encode('utf-8'),
       headers={'Content-Type':'application/json','Authorization':'Bearer '+model.token})
  try:
   with urllib.request.urlopen(req,timeout=180) as resp:
    for raw in resp:
     line=raw.decode('utf-8',errors='replace').strip()
     if not line.startswith('data: '):continue
     if line=='data: [DONE]':break
     try:chunk=json.loads(line[6:])
     except json.JSONDecodeError:continue
     if 'error' in chunk:raise RuntimeError(str(chunk['error']))
     if chunk.get('usage'):usage=chunk['usage']
     if chunk.get('timings'):timings=chunk['timings']
     for choice in chunk.get('choices',[]):
      if choice.get('finish_reason') is not None:finish_reason=choice['finish_reason']
      delta=choice.get('delta') or {}
      if settings.get('capture_reasoning') and delta.get('reasoning_content'):
       reasoning_parts.append(delta['reasoning_content'])
      part=delta.get('content') or ''
      if part:
       if first is None:first=time.monotonic()
       print(part,end='',flush=True);parts.append(part)
  except urllib.error.HTTPError as e:
   raise RuntimeError('llama-server HTTP '+str(e.code)+': '+e.read(1000).decode('utf-8','replace')) from e
  end=time.monotonic()
 finally:
  stop.set();sampler.join(timeout=2);print()
 answer=''.join(parts)
 if reasoning_parts:answer='<think>'+''.join(reasoning_parts)+'</think>'+answer
 met=common_metrics(samples,t0,end,first,usage.get('prompt_tokens'),usage.get('completion_tokens'),settings)
 if usage.get('completion_tokens') is not None:
  met['output_tokens_approx']=usage['completion_tokens']
  if end>t0:met['tokens_per_s_approx']=round(usage['completion_tokens']/(end-t0),3)
 if timings.get('predicted_per_second') is not None:
  met['tokens_per_s_model']=round(timings['predicted_per_second'],3)
 met['input_tokens_estimated']=usage.get('prompt_tokens') is None
 met['metrics_backend']='llama-server'
 met['finish_reason']=finish_reason
 met['truncated_by_token_limit']=finish_reason=='length'
 return answer,met

def common_metrics(samples,t0,end,first,input_tokens,out_tokens,settings):
 met={'total_s':round(end-t0,3),'first_text_s':round(first-t0,3) if first else None,'input_tokens':input_tokens,'output_tokens_approx':out_tokens,'tokens_per_s_approx':round(out_tokens/(end-t0),3) if out_tokens and end>t0 else None,'load_s':settings.get('load_s'),'gpu_mem_peak_gib':max((x.get('gpu_mem_gib',0) for x in samples),default=None),'ram_process_peak_gib':max((x.get('rss_gib',0) for x in samples),default=None),'gpu_util_peak_pct':max((x.get('gpu_util',0) for x in samples),default=None),'cpu_util_peak_pct':max((x.get('cpu_percent',0) for x in samples),default=None),'power_gpu_avg_w':round(sum(x['power_w'] for x in samples if 'power_w' in x)/sum('power_w' in x for x in samples),2) if any('power_w' in x for x in samples) else None}
 power=[x for x in samples if 'power_w' in x]
 if len(power)>1:met['energy_gpu_wh_est']=round(sum((b['t']-a['t'])*(a['power_w']+b['power_w'])/7200 for a,b in zip(power,power[1:])),5)
 return met

def generate(m,tok,model,messages,settings):
 if m['backend']=='gguf':return generate_gguf(m,model,messages,settings)
 import torch
 from transformers import TextIteratorStreamer
 from threading import Thread
 try: prompt=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
 except Exception:prompt='\n'.join(f"{x['role']}: {x['content']}" for x in messages)+'\nassistant:'
 encoded=tok(prompt,return_tensors='pt')
 limit=settings['context']
 if encoded['input_ids'].shape[-1]>limit:raise RuntimeError('Contexto demasiado largo: usa /clear o aumenta /context dentro de límites.')
 device=next(model.parameters()).device
 encoded={k:v.to(device) for k,v in encoded.items()}
 streamer=TextIteratorStreamer(tok,skip_prompt=True,skip_special_tokens=True,timeout=120)
 kwargs={**encoded,'streamer':streamer,'max_new_tokens':settings['tokens'],'do_sample':settings['temp']>0}
 if settings['temp']>0:kwargs.update(temperature=settings['temp'],top_p=.95)
 error=[]
 def work():
  try:
   with torch.inference_mode():model.generate(**kwargs)
  except Exception as e:error.append(str(e));streamer.on_finalized_text('',stream_end=True)
 stop=threading.Event();samples=[];sampler=Thread(target=sample_resources,args=(stop,samples),daemon=True);sampler.start()
 if torch.cuda.is_available():torch.cuda.reset_peak_memory_stats()
 t0=time.monotonic();worker=Thread(target=work,daemon=True);worker.start()
 chunks=[];first=None
 try:
  for part in streamer:
   if first is None:first=time.monotonic()
   print(part,end='',flush=True);chunks.append(part)
 finally:
  worker.join(timeout=2);end=time.monotonic();stop.set();sampler.join(timeout=2);print()
 if error:raise RuntimeError(error[0])
 output=''.join(chunks)
 try: out_tokens=len(tok.encode(output,add_special_tokens=False))
 except Exception:out_tokens=None
 met={'total_s':round(end-t0,3),'first_text_s':round(first-t0,3) if first else None,'input_tokens':int(encoded['input_ids'].shape[-1]),'output_tokens_approx':out_tokens,'tokens_per_s_approx':round(out_tokens/(end-t0),3) if out_tokens and end>t0 else None,'load_s':settings.get('load_s'),'vram_pytorch_peak_gib':gb(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else None,'gpu_mem_peak_gib':max((x.get('gpu_mem_gib',0) for x in samples),default=None),'ram_process_peak_gib':max((x.get('rss_gib',0) for x in samples),default=None),'gpu_util_peak_pct':max((x.get('gpu_util',0) for x in samples),default=None),'cpu_util_peak_pct':max((x.get('cpu_percent',0) for x in samples),default=None),'power_gpu_avg_w':round(sum(x['power_w'] for x in samples if 'power_w' in x)/sum('power_w' in x for x in samples),2) if any('power_w' in x for x in samples) else None}
 power=[x for x in samples if 'power_w' in x]
 if len(power)>1:
  met['energy_gpu_wh_est']=round(sum((b['t']-a['t'])*(a['power_w']+b['power_w'])/7200 for a,b in zip(power,power[1:])),5)
 met['truncated_by_token_limit']=bool(out_tokens is not None and out_tokens>=settings['tokens']-2)
 met['finish_reason']='length_approx' if met['truncated_by_token_limit'] else 'unknown'
 try:met['input_tokens_user']=len(tok.encode(messages[-1]['content'],add_special_tokens=False))
 except Exception:pass
 return output,met

def record(kind,m,prompt,answer,met,settings,group=None,error=None):
 rid=str(uuid.uuid4())
 conn.execute('INSERT INTO runs VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',(rid,timestamp(),kind,m['name'],m['repo'],m['backend'],m['quant'],prompt,answer,json.dumps(met),json.dumps(settings),None,None,group,error));conn.commit()
 return rid

def report_metrics(met):
 for k in ('total_s','first_text_s','tokens_per_s_approx','input_tokens','input_tokens_user','output_tokens_approx','vram_pytorch_peak_gib','gpu_mem_peak_gib','ram_process_peak_gib','gpu_util_peak_pct','cpu_util_peak_pct','power_gpu_avg_w','energy_gpu_wh_est'):
  if met.get(k) is not None:say(f'  {k}: {met[k]}')

def load_safe(m,wait_vram_s=0):
 if _ACTIVE['repo']==m['repo'] and _ACTIVE['loaded'] is not None:
  existing=_ACTIVE['loaded'][1]
  if isinstance(existing,ManagedGGUFServer) and (existing.proc is None or existing.proc.poll() is not None):
   release_active()
  else:
   say('Reutilizando modelo cargado en memoria.')
   return _ACTIVE['loaded']
 release_active()
 if not cached(m['repo']):
  say('Modelo no descargado. Entra en Modelos → Descargar.')
  return None
 deadline=time.monotonic()+max(0,wait_vram_s)
 attempt=0
 while True:
  attempt+=1
  try:
   say('Cargando '+m['name']+'...')
   loaded=engine_load(m)
   _ACTIVE.update(repo=m['repo'],loaded=loaded)
   return loaded
  except Exception as e:
   reason=str(e)
   vram_issue=any(x in reason.lower() for x in ('vram insuficiente','gpu ocupada','vram no detectable'))
   if not vram_issue or time.monotonic()>=deadline:
    say('No se pudo cargar: '+reason)
    if vram_issue and wait_vram_s:
     say('Espera agotada. Modelo pendiente; puedes reanudar la comparación con el mismo ID.')
    return None
   r=resources()
   remain=max(0,int(deadline-time.monotonic()))
   say(f'VRAM insuficiente. Libres: {r.get("vram_free_gib","N/D")} GiB. Reintento en 15 s (máximo {remain} s restantes). Ctrl+C para cancelar.')
   time.sleep(min(15,max(0,deadline-time.monotonic())))

def save_chat(cid,m,messages):
 conn.execute('INSERT INTO conversations VALUES(?,?,?,?) ON CONFLICT(id) DO UPDATE SET messages=excluded.messages',(cid,timestamp(),m['name'],json.dumps(messages,ensure_ascii=False)));conn.commit()

def chat(m=None):
 m=m or choose()
 if not m:return
 loaded=load_safe(m)
 if not loaded:return
 tok,model,load_s=loaded;settings={'temp':0.7,'tokens':512,'context':4096,'load_s':load_s};cid=str(uuid.uuid4());messages=[]
 say('Chat iniciado. /help para comandos. /menu para salir.')
 try:
  while True:
   try: p=ask('\nTú: ')
   except (KeyboardInterrupt,EOFError):break
   if not p:continue
   if p in ('/menu','/exit'):break
   if p=='/help':say('/menu /clear /regen /multi /settings /temp N /tokens N /context N /history');continue
   if p=='/clear':messages=[];save_chat(cid,m,messages);say('Contexto limpio.');continue
   if p=='/settings':say(str(settings));continue
   if p=='/history':say(json.dumps(messages,ensure_ascii=False,indent=2));continue
   if p=='/multi':
    p=multiline_prompt('Mensaje')
    if not p:continue
   if p.startswith(('/temp ','/tokens ','/context ')):
    try:
     key,value=p.split(' ',1);k={'/temp':'temp','/tokens':'tokens','/context':'context'}[key];v=float(value) if k=='temp' else int(value)
     if (k=='temp' and 0<=v<=2) or (k=='tokens' and 16<=v<=16384) or (k=='context' and 256<=v<=16384 and (m['backend']!='gguf' or v<=model.ctx)):settings[k]=v;say('Actualizado.')
     else:say('Valor fuera de rango.')
    except ValueError:say('Número inválido.')
    continue
   if p=='/regen':
    if len(messages)<2:say('Nada que regenerar.');continue
    messages=messages[:-1];p=messages.pop()['content']
   messages.append({'role':'user','content':p});say('IA:')
   try:
    answer,met=generate(m,tok,model,messages,settings);messages.append({'role':'assistant','content':answer});record('chat',m,p,answer,met,settings);report_metrics(met)
    if met.get('truncated_by_token_limit'):say('AVISO: respuesta posiblemente cortada por el límite de tokens.')
   except Exception as e:
    say('Error: '+str(e));record('chat',m,p,'',{},settings,error=str(e));messages.pop()
    if 'out of memory' in str(e).lower():break
   save_chat(cid,m,messages)
 finally:pass  # Se mantiene cargado hasta seleccionar otro modelo o salir del programa.

def compare():
 c=list_models();raw=ask('Modelos (números separados por coma): ')
 try: ids=list(dict.fromkeys(int(x.strip()) for x in raw.split(',')));chosen=[c[i-1] for i in ids if 1<=i<=len(c)]
 except ValueError:say('Selección inválida.');return
 if len(chosen)<2:say('Selecciona al menos dos.');return
 prompt=multiline_prompt('Pregunta')
 if not prompt:return
 group=ask('ID de comparación anterior para reanudar (Enter = nueva): ') or str(uuid.uuid4())
 settings={'temp':0.0,'tokens':4096,'context':4096};say('Comparación '+group)
 for m in chosen:
  exists=conn.execute('SELECT id FROM runs WHERE group_id=? AND model=? AND error IS NULL',(group,m['name'])).fetchone()
  if exists:continue
  say('\n=== '+m['name']+' ===')
  loaded=load_safe(m,wait_vram_s=600)
  if not loaded:
   record('compare',m,prompt,'',{},settings,group,error='Pendiente: modelo no cargado (VRAM, caché o incompatibilidad; ver salida de consola)');continue
  tok,model,load_s=loaded;cfg={**settings,'load_s':load_s}
  try:
   answer,met=generate(m,tok,model,[{'role':'user','content':prompt}],cfg);record('compare',m,prompt,answer,met,cfg,group);report_metrics(met)
   if met.get('truncated_by_token_limit'):say('AVISO: respuesta posiblemente cortada por el límite de tokens.')
  except Exception as e:record('compare',m,prompt,'',{},cfg,group,error=str(e));say('Error: '+str(e))
  finally:
   del model,tok,loaded
   release_active()
 show_group(group)

def show_group(group):
 rows=conn.execute('SELECT id,model,answer,metrics,score,note,error FROM runs WHERE group_id=?',(group,)).fetchall()
 say('\nRESULTADOS (tokens/s aproximados; N/D = no disponible)')
 for i,(rid,name,ans,raw,score,note,error) in enumerate(rows,1):
  met=json.loads(raw);say(f"{i}. {name}: {met.get('total_s','N/D')} s | {met.get('tokens_per_s_approx','N/D')} tok/s | VRAM {met.get('gpu_mem_peak_gib','N/D')} GiB | Nota {score if score is not None else 'sin evaluar'}"+(f' | ERROR {error}' if error else ''))
 while True:
  s=ask('Ver respuesta/evaluar (número) o Enter para volver: ')
  if not s:return
  try:row=rows[int(s)-1]
  except (ValueError,IndexError):continue
  rid,name,ans,raw,score,note,error=row;say('\n'+name+'\n'+(ans or '[sin respuesta]'));report_metrics(json.loads(raw))
  val=ask('Nota manual 0-100 (Enter omitir): ')
  if val:
   try:
    v=float(val)
    if not 0<=v<=100:raise ValueError()
    obs=ask('Comentario breve: ')
    conn.execute('UPDATE runs SET score=?,note=? WHERE id=?',(v,obs,rid));conn.commit();say('Evaluación guardada.')
   except ValueError:say('Nota inválida.')

def stats():
 while True:
  say('\n1. Últimos experimentos  2. Ver comparación  3. Exportar CSV/JSON  4. Gráfica PNG  0. Volver')
  op=ask('> ')
  if op=='0':return
  if op=='1':
   for row in conn.execute('SELECT substr(id,1,8),created,kind,model,score,group_id FROM runs ORDER BY created DESC LIMIT 30'):say(' | '.join(str(x)[:36] for x in row))
  elif op=='2':
   groups=conn.execute('SELECT group_id,count(*) FROM runs WHERE kind="compare" GROUP BY group_id ORDER BY max(created) DESC LIMIT 10').fetchall()
   for i,(g,n) in enumerate(groups,1):say(f'{i}. {g} ({n} modelos)')
   try:
    n=int(ask('Número: '))
    if 1<=n<=len(groups):show_group(groups[n-1][0])
   except ValueError:pass
  elif op=='3':
   cols=[x[1] for x in conn.execute('PRAGMA table_info(runs)')];rows=conn.execute('SELECT * FROM runs').fetchall()
   with (DATA/'runs.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.writer(f);w.writerow(cols);w.writerows(rows)
   (DATA/'runs.json').write_text(json.dumps([dict(zip(cols,row)) for row in rows],ensure_ascii=False,indent=2))
   say('Exportado en '+str(DATA))
  elif op=='4':
   try:
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    rows=conn.execute('SELECT model,metrics FROM runs WHERE error IS NULL').fetchall();data={}
    for name,raw in rows:
     val=json.loads(raw).get('tokens_per_s_approx')
     if val:data.setdefault(name,[]).append(val)
    if not data:say('Aún no hay métricas.');continue
    names=list(data);vals=[sum(data[k])/len(data[k]) for k in names]
    fig,ax=plt.subplots(figsize=(max(8,len(names)*.7),5));ax.bar(names,vals);ax.set_ylabel('Tokens/s aproximados');ax.tick_params(axis='x',rotation=45);fig.tight_layout();p=DATA/'throughput.png';fig.savefig(p);plt.close(fig);say('Gráfica: '+str(p))
   except Exception as e:say('No se pudo crear gráfica: '+str(e))

def model_menu():
 while True:
  say('\n1. Ver catálogo  2. Descargar modelo  3. Añadir modelo  4. Borrar caché de modelo  5. Descargar recomendados  0. Volver')
  op=ask('> ')
  if op=='0':return
  if op=='1':list_models()
  if op=='2':download(choose())
  if op=='3':
   name=ask('Nombre: ');repo=ask('ID Hugging Face (organización/modelo): ')
   if not name or repo.count('/')!=1 or '..' in repo:say('ID inválido.');continue
   try:size=float(ask('Parámetros en miles de millones (ej. 7): '))
   except ValueError:continue
   backend=ask('Backend hf o gguf [hf]: ') or 'hf';quant=ask('Cuantización fp16 o nf4 [nf4]: ') or 'nf4'
   if backend not in ('hf','gguf') or quant not in ('fp16','nf4'):say('Opciones inválidas.');continue
   c=catalog();c.append({'name':name,'repo':repo,'size':size,'backend':backend,'quant':quant});save_catalog(c);say('Añadido al catálogo (compatibilidad sin verificar).')
  if op=='4':
   m=choose()
   if not m:continue
   p=Path.home()/'.cache/huggingface/hub'/('models--'+m['repo'].replace('/','--'))
   if not p.exists():say('No se encontró caché estándar.');continue
   say('ATENCIÓN: otros programas pueden compartir esta caché: '+str(p))
   if ask('Escribe BORRAR para eliminarla: ')=='BORRAR':
    shutil.rmtree(p);say('Eliminada. Comprueba posibles blobs compartidos del caché.')
  if op=='5':
   say('Se recomienda descargar por separado para revisar espacio. No se ejecutan descargas masivas sin confirmación.')
   for m in catalog()[:5]:say(m['name']+' - '+('caché detectada' if cached(m['repo']) else 'pendiente'))
   if ask('¿Descargar los cinco modelos base uno a uno? [s/N]: ').lower()=='s':
    for m in catalog()[:5]:
     if not cached(m['repo']):download(m)

atexit.register(release_active)

def main():
 say('TFM AI LAB · Terminal · datos en '+str(DATA))
 while True:
  say('\n1. Modelos   2. Chat   3. Comparar   4. Historial/estadísticas   5. Servidor   6. Benchmark FEN → JSON   0. Salir')
  try:op=ask('> ')
  except (EOFError,KeyboardInterrupt):break
  if op=='0':break
  if op=='1':model_menu()
  elif op=='2':chat()
  elif op=='3':compare()
  elif op=='4':stats()
  elif op=='5':say(json.dumps(resources(),ensure_ascii=False,indent=2))
  elif op=='6':
   import fen_benchmark
   fen_benchmark.menu(sys.modules[__name__])
if __name__=='__main__':
 try:main()
 finally:release_active();conn.close()
