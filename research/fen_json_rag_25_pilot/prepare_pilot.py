"""Prepare five validation positions and 25 ranked train-only demonstrations each."""
import json,random,sys,time,heapq,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent; OLD=Path.home()/'fen-json-rag-20261120'; sys.path.insert(0,str(OLD))
from prepare_demonstrations import features,distance,hashfile,TRAIN,EXPECTED
VALID=Path.home()/'FEN_to_JSON_Dataset/data/processed/validation.jsonl'; VALID_HASH='212aca1046cfd8a24f5696644b956f5773c6e2f587e601b12651900872141121'
if (ROOT/'pilot.json').exists():raise SystemExit('Pilot already exists')
if hashfile(TRAIN)!=EXPECTED or hashfile(VALID)!=VALID_HASH:raise RuntimeError('Dataset fingerprint mismatch')
start=time.monotonic(); train=[]; boards=set()
with TRAIN.open(encoding='utf8') as f:
 for n,line in enumerate(f,1):
  r=json.loads(line); ft=features(r['fen'])
  if ft[0]!=r['json']['board']:raise ValueError('invalid training board '+str(n))
  train.append((n,r,ft));boards.add(r['fen'].split()[0])
index_time=time.monotonic()-start; candidates=[]
with VALID.open(encoding='utf8') as f:
 for n,line in enumerate(f,1):
  r=json.loads(line);fen=r['fen'];fields=fen.split();gt=r['json'];expected={'board':features(fen)[0],'turn':fields[1],'castling':fields[2],'en_passant':fields[3],'halfmove_clock':int(fields[4]),'fullmove_number':int(fields[5])}
  if expected!=gt:raise ValueError('validation target mismatch '+str(n))
  if fields[0] not in boards:candidates.append((n,r,len(gt['board'])))
rng=random.Random(20261120); chosen=[]
def choose(pool):
 pool=[x for x in pool if x[0] not in {y[0] for y in chosen}];rng.shuffle(pool)
 if not pool:raise RuntimeError('stratum empty')
 chosen.append(pool[0])
choose([x for x in candidates if x[1]['fen'].split()[3]!='-'])
for low,high in [(2,12),(13,20),(21,27),(28,32)]:choose([x for x in candidates if low<=x[2]<=high])
positions=[]
for ix,(n,row,pieces) in enumerate(chosen,1):
 target=features(row['fen']);t=time.monotonic();best=[]
 for line,r,ft in train:
  if ft[0]==target[0]:continue
  d=distance(ft,target);item=(-d,-line)
  if len(best)<25:heapq.heappush(best,item)
  elif item>best[0]:heapq.heapreplace(best,item)
 candidates25=sorted([(-d,-line) for d,line in best]); examples=[]
 for d,line in candidates25:
  r=train[line-1][1];examples.append({'source_id':f'train:{line}','distance':d,'fen':r['fen'],'json':r['json']})
 positions.append({'id':f'PILOT_{ix:03}','source_id':f'validation:{n}','fen':row['fen'],'reference':row['json'],'pieces':pieces,'retrieval_seconds':time.monotonic()-t,'examples':examples})
result={'purpose':'exploratory validation; no test split used','seed':20261120,'train_sha256':EXPECTED,'validation_sha256':VALID_HASH,'sampling':'one en passant plus one from each piece-count stratum 2-12, 13-20, 21-27, 28-32; exclude train board placements','retrieval':'occupied square symbol mismatches + 0.5 piece-count L1 + 2 per metadata mismatch for turn/castling/en-passant presence; ties by train line','index_seconds':index_time,'positions':positions}
(ROOT/'pilot.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8');print('Prepared',len(positions),'validation positions and 25 ranked training examples each.',flush=True)

