"""Create reproducible validation-only pilot; never accesses the test split."""
import collections,datetime,hashlib,itertools,json,random,sqlite3,subprocess,sys
from pathlib import Path
from core import reference,ident
SEED=20261112
TEMPS=[0.0,0.2,0.6,1.0];SHOTS=[0,1,2,5];INSTRUCTIONS=['direct','guided']
ROOT=Path.home()/'FEN_to_JSON_Dataset';SPLITS=ROOT/'data/processed'

def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
 return h.hexdigest()
def difficulty(n):return 'simple' if n<=10 else ('medium' if n<=22 else 'complex')
def load(split):
 rows=[]
 with (SPLITS/(split+'.jsonl')).open(encoding='utf8') as f:
  for i,line in enumerate(f,1):
   x=json.loads(line);ref=reference(x['fen'])
   if ref!=x['json']:raise ValueError(f'Reference mismatch {split}:{i}')
   rows.append({'id':f'{split}:{i}','fen':x['fen'],'reference':ref,'pieces':len(ref['board']),'difficulty':difficulty(len(ref['board']))})
 return rows

def choose(rows,rng,diff,used,predicate=lambda x:True):
 pool=[x for x in rows if x['difficulty']==diff and x['fen'] not in used and predicate(x)]
 if not pool:raise ValueError('No candidates for '+diff)
 item=rng.choice(pool);used.add(item['fen']);return item

def create(out):
 out.mkdir(parents=True,exist_ok=False);rng=random.Random(SEED)
 train=load('train');val=load('validation');used=set()
 # Diverse training-only demonstrations, nested across shot counts.
 examples=[choose(train,rng,'simple',used),choose(train,rng,'medium',used,lambda x:x['reference']['en_passant']!='-'),choose(train,rng,'complex',used,lambda x:x['reference']['castling']=='KQkq'),choose(train,rng,'medium',used,lambda x:x['reference']['halfmove_clock']>0),choose(train,rng,'complex',used,lambda x:x['reference']['castling']=='-')]
 positions=[choose(val,rng,'simple',used),choose(val,rng,'medium',used,lambda x:x['reference']['en_passant']!='-'),choose(val,rng,'complex',used,lambda x:x['reference']['castling']=='KQkq')]
 modelrepo='nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB';cache=Path.home()/'.cache/huggingface/hub'/('models--'+modelrepo.replace('/','--'));revision=(cache/'refs/main').read_text().strip();files=list((cache/'snapshots'/revision).glob('*.gguf'));q=[p for p in files if 'Q4_K_M' in p.name.upper()]
 if len(q)!=1:raise RuntimeError('Expected exactly one Q4_K_M model')
 binary=Path.home()/'llama.cpp/build-cuda/bin/llama-server'
 import os
 env=os.environ.copy();lib=Path.home()/'cuda-11.8/lib64';env['LD_LIBRARY_PATH']=str(lib)+(':'+env['LD_LIBRARY_PATH'] if env.get('LD_LIBRARY_PATH') else '')
 version=subprocess.run([str(binary),'--version'],text=True,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,check=True).stdout.strip()
 cfg={'design_version':'1.0','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'seed':SEED,'phase':'validation_pilot','dataset_commit':subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),'dataset_sha256':{k:sha(SPLITS/(k+'.jsonl')) for k in ('train','validation')},'reference_validation':{'train':len(train),'validation':len(val),'method':'independent FEN parser matched all dataset JSON targets'},'model':{'repo':modelrepo,'revision':revision,'filename':q[0].name,'file_sha256':sha(q[0]),'quant':'Q4_K_M','backend':'llama-server','server_version':version},'context':8192,'max_output_tokens':4096,'sampling':{'top_k':40,'top_p':0.95,'min_p':0.05,'repeat_penalty':1.1,'repeat_last_n':64,'cache_prompt':False},'positions':positions,'examples':examples,'design':'All 32 temperature × shot × instruction configurations on each of 3 validation positions; 16 balanced extra repeats = 112 runs. Three positions are not independent across configurations; subset repeated twice. Test split not accessed.','full_plan':'After approval, sample 20 test positions, 32 configurations, 5 repeats = 3200 independent conversations.'}
 (out/'config.json').write_text(json.dumps(cfg,indent=2,ensure_ascii=False),encoding='utf8')
 db=sqlite3.connect(out/'study.sqlite3');db.execute('PRAGMA journal_mode=WAL');db.executescript('CREATE TABLE runs(id TEXT PRIMARY KEY,position_id TEXT,temperature REAL,shots INTEGER,instruction TEXT,repetition INTEGER,seed INTEGER,status TEXT,data TEXT);')
 jobs=[]
 for ti,temp in enumerate(TEMPS):
  for si,shots in enumerate(SHOTS):
   for ii,instruction in enumerate(INSTRUCTIONS):
    for pos in positions:
     jobid=ident(pos['id'],temp,shots,instruction,0);seed=int(jobid[:8],16)&0x7fffffff;jobs.append((jobid,pos['id'],temp,shots,instruction,0,seed,'pending',None))
    if (ti+si+ii)%2==0:
     pos=positions[(ti+si+ii)%3];jobid=ident(pos['id'],temp,shots,instruction,1);seed=int(jobid[:8],16)&0x7fffffff;jobs.append((jobid,pos['id'],temp,shots,instruction,1,seed,'pending',None))
 assert len(jobs)==112
 rng.shuffle(jobs);db.executemany('INSERT INTO runs VALUES(?,?,?,?,?,?,?,?,?)',jobs);db.commit();db.close()
 print('Created',out,'pilot jobs',len(jobs),'validation positions',[(p['id'],p['difficulty'],p['pieces']) for p in positions],flush=True)
if __name__=='__main__':create(Path(sys.argv[1]))
