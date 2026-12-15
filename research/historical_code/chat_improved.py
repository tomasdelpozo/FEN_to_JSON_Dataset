"""Interactive chat with exact multiline input and bounded, observable generation."""
import contextlib,hashlib,json,os,threading,time,urllib.request,urllib.error,uuid
from pathlib import Path

DEFAULT_OUTPUT=4096
DEFAULT_CONTEXT=8192
class ChatError(Exception): pass
class Occupied(ChatError): pass

def gpu_clear():
 import pynvml as n
 try:
  n.nvmlInit();h=n.nvmlDeviceGetHandleByIndex(0)
  for proc in n.nvmlDeviceGetComputeRunningProcesses(h):
   try: uid=os.stat('/proc/'+str(proc.pid)).st_uid
   except FileNotFoundError: continue
   if uid!=os.getuid(): raise Occupied('GPU occupied by a compute process belonging to another user')
 except Occupied: raise
 except Exception as e: raise Occupied('Cannot verify GPU occupancy: '+str(e)) from e
 finally:
  with contextlib.suppress(Exception): n.nvmlShutdown()

def read_message(read=input,write=print):
 """Preserve line content exactly; /send on a line by itself ends a message."""
 first=read('Tú (termina con /send; /short texto para una línea): ')
 if first.startswith('/short '):return first[len('/short '):]
 if first in ('/menu','/exit','/new','/clear','/regen','/help','/settings','/history') or first.startswith(('/temp ','/tokens ','/context ')):return first
 if first=='/send':return ''
 legacy=first=='/multi'
 lines=[] if legacy else [first]
 while True:
  line=read('')
  if line=='/send' or (legacy and line=='/end'):return '\n'.join(lines)
  lines.append(line)

def request(server,path,data):
 req=urllib.request.Request(server.url+path,data=json.dumps(data,ensure_ascii=False).encode('utf-8'),headers={'Content-Type':'application/json','Authorization':'Bearer '+server.token})
 with urllib.request.urlopen(req,timeout=60) as r:return json.loads(r.read().decode('utf-8'))

def preflight(m,tok,model,messages,settings):
 cap=int(settings['tokens']);ctx=int(settings['context'])
 if cap<=0:raise ChatError('El límite de salida debe ser positivo.')
 if m['backend']=='hf':
  try: prompt=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
  except Exception as e:raise ChatError('No se pudo aplicar la plantilla del modelo: '+str(e)) from e
  enc=tok(prompt,return_tensors='pt',add_special_tokens=False)
  n=int(enc['input_ids'].shape[-1]); model_cap=getattr(model.config,'max_position_embeddings',None)
  if isinstance(model_cap,int) and model_cap>0:ctx=min(ctx,model_cap)
  prepared={'prompt':prompt,'encoded':enc}
 else:
  if ctx>model.ctx:raise ChatError(f'GGUF cargado con contexto {model.ctx}; recarga el modelo para usar {ctx}.')
  prompt=request(model,'/apply-template',{'messages':messages})['prompt']
  data=request(model,'/tokenize',{'content':prompt,'add_special':True,'parse_special':True})
  n=len(data['tokens']);prepared={'prompt':prompt}
 if n+cap>ctx:raise ChatError(f'El prompt requiere {n} tokens y la salida {cap}, pero el contexto disponible es {ctx}; reduce la salida o inicia un chat nuevo.')
 return {'input_tokens':n,'context':ctx,'output_limit':cap,**prepared}

def load_chat(lab,m):
 gpu_clear()
 if m['backend']=='gguf':
  existing=lab._ACTIVE.get('loaded')
  if existing and lab._ACTIVE.get('repo')==m['repo'] and getattr(existing[1],'ctx',0)<DEFAULT_CONTEXT:lab.release_active()
  old=os.environ.get('TFM_GGUF_CTX');os.environ['TFM_GGUF_CTX']=str(DEFAULT_CONTEXT)
  try:return lab.load_safe(m)
  finally:
   if old is None:os.environ.pop('TFM_GGUF_CTX',None)
   else:os.environ['TFM_GGUF_CTX']=old
 return lab.load_safe(m)

def run_hf(lab,m,tok,model,messages,settings,prepared,show=True):
 import torch
 from transformers import TextIteratorStreamer,StoppingCriteria,StoppingCriteriaList
 class SafeStop(StoppingCriteria):
  def __init__(self):self.checked=0;self.reason=None
  def __call__(self,input_ids,scores,**kwargs):
   now=time.monotonic()
   if now-self.checked>1:
    self.checked=now
    try:gpu_clear()
    except Occupied as e:self.reason=str(e);return True
   return False
 stopper=SafeStop(); encoded={k:v.to(next(model.parameters()).device) for k,v in prepared['encoded'].items()}
 streamer=TextIteratorStreamer(tok,skip_prompt=True,skip_special_tokens=True,timeout=300)
 kwargs={**encoded,'streamer':streamer,'max_new_tokens':settings['tokens'],'do_sample':settings['temp']>0,'stopping_criteria':StoppingCriteriaList([stopper])}
 if settings['temp']>0:kwargs.update(temperature=settings['temp'],top_p=.95)
 result={};errors=[]
 def work():
  try:
   with torch.inference_mode():result['tokens']=model.generate(**kwargs)
  except BaseException as e:errors.append(repr(e));streamer.on_finalized_text('',stream_end=True)
 stop=threading.Event();samples=[];sampling=threading.Thread(target=lab.sample_resources,args=(stop,samples),daemon=True);sampling.start()
 if torch.cuda.is_available():torch.cuda.reset_peak_memory_stats()
 t0=time.monotonic();thread=threading.Thread(target=work,daemon=True);thread.start();chunks=[];stream_error=None
 try:
  for chunk in streamer:
   chunks.append(chunk)
   if show:print(chunk,end='',flush=True)
 except Exception as e:stream_error=repr(e)
 finally:
  thread.join();end=time.monotonic();stop.set();sampling.join(timeout=3)
  if show:print()
 if errors or stream_error:raise ChatError('Generation error: '+str(errors or stream_error)+'; partial output: '+''.join(chunks))
 ids=result['tokens'][0,prepared['input_tokens']:];count=int(ids.shape[0]); raw=tok.decode(ids,skip_special_tokens=False);answer=''.join(chunks)
 eos=tok.eos_token_id; configured=getattr(getattr(model,'generation_config',None),'eos_token_id',None); eosset=set(eos if isinstance(eos,list) else [eos]);eosset.update(configured if isinstance(configured,list) else [configured]);last=int(ids[-1]) if count else None
 reason='interrupted_other_user' if stopper.reason else ('eos' if last in eosset else ('length' if count>=settings['tokens'] else 'other'))
 met=lab.common_metrics(samples,t0,end,None,prepared['input_tokens'],count,settings)
 met.update(output_tokens=count,output_tokens_exact=True,finish_reason=reason,output_limit=settings['tokens'],context=prepared['context'],raw_decoded=raw,stop_error=stopper.reason)
 return answer,met

def run_gguf(lab,m,tok,model,messages,settings,prepared,show=True):
 stop=threading.Event();samples=[];sampler=threading.Thread(target=lab.sample_resources,args=(stop,samples),daemon=True);sampler.start();parts=[];reasoning=[];usage={};finish=None;failure=None;t0=time.monotonic()
 payload={'model':'local','messages':messages,'stream':True,'max_tokens':settings['tokens'],'temperature':settings['temp'],'stream_options':{'include_usage':True},'seed':42}
 req=urllib.request.Request(model.url+'/v1/chat/completions',data=json.dumps(payload,ensure_ascii=False).encode(),headers={'Content-Type':'application/json','Authorization':'Bearer '+model.token})
 try:
  with urllib.request.urlopen(req,timeout=300) as resp:
   for raw in resp:
    gpu_clear();line=raw.decode('utf-8','replace').strip()
    if not line.startswith('data: ') or line=='data: [DONE]':continue
    event=json.loads(line[6:]);usage=event.get('usage') or usage
    if event.get('error'):raise ChatError(str(event['error']))
    for choice in event.get('choices',[]):
     finish=choice.get('finish_reason') or finish;delta=choice.get('delta') or {}
     if delta.get('reasoning_content'):reasoning.append(delta['reasoning_content'])
     part=delta.get('content') or ''
     if part:
      parts.append(part)
      if show:print(part,end='',flush=True)
 except Exception as e:failure=repr(e)
 finally:
  end=time.monotonic();stop.set();sampler.join(timeout=3)
  if show:print()
  if failure:
   with contextlib.suppress(Exception):model.close()
 answer=''.join(parts); actual=usage.get('prompt_tokens'); output=usage.get('completion_tokens')
 met=lab.common_metrics(samples,t0,end,None,actual,output,settings)
 met.update(preflight_input_tokens=prepared['input_tokens'],input_tokens=actual,output_tokens=output,output_tokens_exact=output is not None,output_limit=settings['tokens'],context=prepared['context'],finish_reason=('error' if failure else ('eos' if finish=='stop' else (finish or 'unknown'))),reasoning=''.join(reasoning),error=failure)
 if actual is not None and actual!=prepared['input_tokens']:met['token_count_warning']=f'template preflight {prepared["input_tokens"]}, server reports {actual}'
 return answer,met

def generate(lab,m,tok,model,messages,settings,show=True):
 gpu_clear(); prepared=preflight(m,tok,model,messages,settings)
 if show:print(f"Tokens de entrada: {prepared['input_tokens']}; límite de salida: {prepared['output_limit']}; contexto: {prepared['context']}")
 answer,met=(run_hf if m['backend']=='hf' else run_gguf)(lab,m,tok,model,messages,settings,prepared,show)
 met['formatted_prompt']=prepared['prompt'];met['user_prompt_sha256']=hashlib.sha256(messages[-1]['content'].encode('utf-8')).hexdigest()
 return answer,met

def chat(lab,m=None):
 m=m or lab.choose()
 if not m:return
 try:loaded=load_chat(lab,m)
 except Occupied as e:lab.say(str(e));return
 if not loaded:return
 tok,model,load=loaded;settings={'temp':0.7,'tokens':DEFAULT_OUTPUT,'context':DEFAULT_CONTEXT,'load_s':load};messages=[];cid=str(uuid.uuid4())
 lab.say('Chat iniciado. Escribe varias líneas y termina con /send. Para una línea usa /short texto. /help para comandos.')
 while True:
  try:p=read_message()
  except (EOFError,KeyboardInterrupt):break
  if p=='':continue
  if p in ('/menu','/exit'):break
  if p=='/help':lab.say('/send /short texto /multi /regen /new /clear /settings /temp N /tokens N /context N /history /menu');continue
  if p in ('/new','/clear'):
   messages=[];cid=str(uuid.uuid4());lab.save_chat(cid,m,messages);lab.say('Nueva conversación sin historial; modelo conservado.');continue
  if p=='/settings':lab.say(str(settings));continue
  if p=='/history':lab.say(json.dumps(messages,ensure_ascii=False,indent=2));continue
  if p.startswith(('/temp ','/tokens ','/context ')) and '\n' not in p:
   try:
    name,value=p.split(' ',1);k={'/temp':'temp','/tokens':'tokens','/context':'context'}[name];v=float(value) if k=='temp' else int(value)
    if (k=='temp' and 0<=v<=2) or (k=='tokens' and 1<=v<=16384) or (k=='context' and 256<=v<=16384 and (m['backend']!='gguf' or v<=model.ctx)):settings[k]=v;lab.say('Actualizado.')
    else:lab.say('Valor fuera de rango o contexto GGUF no disponible.')
   except ValueError:lab.say('Número inválido.')
   continue
  previous=None
  if p=='/regen':
   if len(messages)<2 or messages[-1].get('role')!='assistant' or messages[-2].get('role')!='user':lab.say('Nada que regenerar.');continue
   previous=list(messages);p=messages[-2]['content'];messages=messages[:-2]
  messages.append({'role':'user','content':p});lab.say('IA:')
  try:
   answer,met=generate(lab,m,tok,model,messages,settings);print(f"Tokens entrada: {met.get('input_tokens')}; salida: {met.get('output_tokens')}; límite: {met['output_limit']}; finalización: {met['finish_reason']}")
   if met.get('error') or met['finish_reason']=='interrupted_other_user':raise ChatError(str(met.get('error') or met.get('stop_error')))
   messages.append({'role':'assistant','content':answer});lab.record('chat',m,p,answer,met,settings)
  except Exception as e:
   lab.say('Error: '+str(e));lab.record('chat',m,p,'',{},settings,error=str(e));messages.pop()
   if previous is not None:messages=previous
   if 'out of memory' in str(e).lower() or isinstance(e,Occupied):break
  lab.save_chat(cid,m,messages)
