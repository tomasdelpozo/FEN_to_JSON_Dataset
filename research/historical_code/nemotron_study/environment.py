import datetime,hashlib,json,platform,subprocess,sys
from pathlib import Path
root=Path.home()/'nemotron-fen-study-20261112';out=root/'study';binary=Path.home()/'llama.cpp/build-cuda/bin/llama-server';h=hashlib.sha256()
with binary.open('rb') as f:
 for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader,nounits'],text=True).strip()
info={'recorded_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'platform':platform.platform(),'python':sys.version,'gpu_name_total_mib_driver':gpu,'llama_server_binary_sha256':h.hexdigest(),'power_and_vram_measurement':'device-wide, sampled at 0.5s; energy includes baseline; other-user GPU compute causes pause'}
(out/'environment.json').write_text(json.dumps(info,indent=2,ensure_ascii=False),encoding='utf8');print(info)
