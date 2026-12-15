"""Record exact cached model files and software for reproducibility; no network."""
import hashlib,json,os,platform,sys,time
from pathlib import Path
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
from huggingface_hub import snapshot_download
import torch,transformers,reportlab
root=Path(__file__).resolve().parent; dest=root/'manifest_v2.json'
if dest.exists():raise SystemExit('Manifest exists; refusing to overwrite')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
models=[]
for repo in ['Qwen/Qwen2.5-1.5B-Instruct','nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB']:
 snap=Path(snapshot_download(repo_id=repo,local_files_only=True,allow_patterns=['*.gguf'] if repo.startswith('nvidia/') else None)); files=sorted(x for x in snap.rglob('*') if x.is_file() and (x.suffix in ('.gguf','.safetensors','.json') or x.name.endswith('.model'))); models.append({'repo':repo,'snapshot':snap.name,'files':[{'name':str(x.relative_to(snap)),'bytes':x.stat().st_size,'sha256':sha(x)} for x in files]})
manifest={'created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'python':sys.version,'platform':platform.platform(),'torch':torch.__version__,'transformers':transformers.__version__,'reportlab':reportlab.Version,'cuda_runtime':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),'models':models,'code_sha256':{x:sha(root/x) for x in ['runner.py','evaluation.py','preliminary_report.py','prepare_demonstrations.py','benchmark_fens.json','benchmark_ground_truth.json','demonstrations_v3.json']},'max_requests':200,'planned_requests':160,'generation':{'temperature':0,'max_new_tokens':2048,'repetition_penalty':1.0,'single_run_per_condition':True}}
dest.write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf8');print('Manifest saved:',dest)
