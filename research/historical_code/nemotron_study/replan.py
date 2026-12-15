"""Replan to 3 validation positions × 32 conditions × 2 independent repeats."""
import collections,datetime,itertools,json,random,sqlite3,sys
from pathlib import Path
from core import ident,split_reasoning,evaluate
from prepare import TEMPS,SHOTS,INSTRUCTIONS,SEED

def make(source,out):
 oldcfg=json.loads((source/'config.json').read_text(encoding='utf8'));old=sqlite3.connect(source/'study.sqlite3');done=old.execute("select id,position_id,temperature,shots,instruction,repetition,seed,status,data from runs where status='completed'").fetchall();old.close()
 positions=oldcfg['positions'];assert len(positions)==3 and {p['difficulty'] for p in positions}=={'simple','medium','complex'}
 rng=random.Random(SEED+192);jobs=[]
 for p in positions:
  for temp in TEMPS:
   for shots in SHOTS:
    for instruction in INSTRUCTIONS:
     for rep in range(2):
      jid=ident(p['id'],temp,shots,instruction,rep);jobs.append((jid,p['id'],temp,shots,instruction,rep,int(jid[:8],16)&0x7fffffff,'pending',None))
 assert len(jobs)==192
 jobmap={r[0]:r for r in jobs};reuse={}
 for r in done:
  if r[0] in jobmap:
   data=json.loads(r[8]);reason,final,mode=split_reasoning(data['raw_response']);data.update(reasoning=reason,final_response=final,reasoning_separation=mode,evaluation=evaluate(final,data['reference'],incomplete=data['finish_reason'] in ('limit','error','interrupted','unknown')),reused_from=str(source))
   reuse[r[0]]=(*r[:7],'completed',json.dumps(data,ensure_ascii=False))
 if len(reuse)!=len(done):raise RuntimeError('A completed previous inference is not compatible')
 groups={(r[2],r[3]):r for r in reuse.values()}
 if len(groups)!=len(reuse):raise RuntimeError('Reused jobs collide within check strata')
 chosen=list(reuse.values());n_instruction=collections.Counter(r[4] for r in chosen);n_pos=collections.Counter(r[1] for r in chosen)
 for temp,shots in itertools.product(TEMPS,SHOTS):
  if (temp,shots) in groups:continue
  allowed=[x for x in INSTRUCTIONS if n_instruction[x]<8];ins=min(allowed,key=lambda x:(n_instruction[x],rng.random()))
  pos=min(positions,key=lambda p:(n_pos[p['id']],rng.random()));rid=ident(pos['id'],temp,shots,ins,0);r=jobmap[rid];chosen.append(r);n_instruction[ins]+=1;n_pos[pos['id']]+=1
 assert len(chosen)==16 and len({(r[2],r[3]) for r in chosen})==16 and sorted(n_instruction.values())==[8,8]
 check_ids=[r[0] for r in chosen];check_pending=[r for r in chosen if r[0] not in reuse];rest=[r for r in jobs if r[0] not in set(check_ids)];rng.shuffle(check_pending);rng.shuffle(rest)
 ordered=list(reuse.values())+check_pending+rest;assert len(ordered)==192 and len({r[0] for r in ordered})==192
 out.mkdir(parents=True,exist_ok=False);cfg=dict(oldcfg);cfg.update(phase='exploratory_validation',design_version='2.0',design='3 validation positions (simple, medium, complex) × 4 temperatures × 4 shot counts × 2 instruction styles × 2 independent repetitions = 192. Initial 16 cover every temperature × shot pair, balance instruction styles, and include the two compatible earlier responses. Remaining order randomized; the first 16 are stratified, not randomized with the remaining 176. The test split is not accessed.',repetitions=2,total_runs=192,validation_check_ids=check_ids,reused_inferences=len(reuse),source_pilot=str(source),updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
 (out/'config.json').write_text(json.dumps(cfg,indent=2,ensure_ascii=False),encoding='utf8');db=sqlite3.connect(out/'study.sqlite3');db.execute('PRAGMA journal_mode=WAL');db.execute('CREATE TABLE runs(id TEXT PRIMARY KEY,position_id TEXT,temperature REAL,shots INTEGER,instruction TEXT,repetition INTEGER,seed INTEGER,status TEXT,data TEXT)');db.executemany('INSERT INTO runs VALUES(?,?,?,?,?,?,?,?,?)',ordered);db.commit();db.close()
 print('Created',out,'jobs',len(ordered),'reused',len(reuse),'check=16',dict(n_pos),dict(n_instruction),flush=True)
if __name__=='__main__':make(Path(sys.argv[1]),Path(sys.argv[2]))
