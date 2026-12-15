"""Prepare reproducible train-only demonstrations; no model calls."""
import hashlib,json,heapq,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
TRAIN=Path.home()/'FEN_to_JSON_Dataset/data/processed/train.jsonl'
EXPECTED='0611866af713cdd24b78f0ddf3278c8866104fb9701b22a03517e9c979138592'
def hashfile(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''): h.update(b)
 return h.hexdigest()
def board_from_fen(fen):
 result={}
 for rank,row in zip(range(8,0,-1),fen.split()[0].split('/')):
  file=0
  for c in row:
   if c.isdigit():file+=int(c)
   else:result['abcdefgh'[file]+str(rank)]=c;file+=1
  if file!=8:raise ValueError('bad rank')
 return result
def features(fen):
 f=fen.split(); board=board_from_fen(fen); count=tuple(list(board.values()).count(p) for p in 'PNBRQKpnbrqk'); return board,count,f[1],f[2],f[3]!='-'
def distance(a,b):
 return sum(a[0].get(k)!=b[0].get(k) for k in set(a[0])|set(b[0]))+0.5*sum(abs(x-y) for x,y in zip(a[1],b[1]))+2*sum(x!=y for x,y in zip(a[2:],b[2:]))
def prepare():
 if hashfile(TRAIN)!=EXPECTED:raise RuntimeError('training split hash mismatch')
 fens=json.loads((ROOT/'benchmark_fens.json').read_text(encoding='utf8')); truth=json.loads((ROOT/'benchmark_ground_truth.json').read_text(encoding='utf8'))
 for x in fens:
  if board_from_fen(x['fen'])!=truth[x['id']]['board']:raise ValueError('ground truth board mismatch')
 queries={x['id']:features(x['fen']) for x in fens}; fixed={}; start=time.monotonic(); training=[]
 with TRAIN.open(encoding='utf8') as f:
  for n,line in enumerate(f,1):
   row=json.loads(line); ft=features(row['fen'])
   if ft[0]!=row['json']['board']:raise ValueError('train board mismatch line '+str(n))
   if n in (23947,62008,15637,33363):fixed[n]=row
   training.append((n,row,ft))
 index_seconds=time.monotonic()-start; out={}; retrieval_seconds={}
 for x in fens:
  t=time.monotonic();q=[];query=queries[x['id']]
  for n,row,ft in training:
   if ft[0]==query[0]:continue
   d=distance(ft,query);item=(-d,-n,row)
   if len(q)<4:heapq.heappush(q,item)
   elif item[:2]>q[0][:2]:heapq.heapreplace(q,item)
  found=sorted(q,key=lambda z:(-z[0],-z[1]));out[x['id']]=[{'source_id':f'train:{-n}','distance':-d,**r} for d,n,r in found]
  retrieval_seconds[x['id']]=time.monotonic()-t
  assert len(out[x['id']])==4 and all(z['fen'].split()[0]!=x['fen'].split()[0] for z in out[x['id']])
 fixed=[{'source_id':f'train:{n}',**fixed[n]} for n in (23947,62008,15637,33363)]
 if any(z['fen'].split()[0]==x['fen'].split()[0] for z in fixed for x in fens):raise ValueError('fixed demonstration board overlaps benchmark')
 path=ROOT/'demonstrations_v3.json'
 if path.exists():raise RuntimeError('demonstrations already exist; will not overwrite')
 path.write_text(json.dumps({'train_sha256':EXPECTED,'method':'square mismatches + 0.5 piece count L1 + 2 per turn/castling/EP-presence mismatch; ties by train line','precompute_seconds':time.monotonic()-start,'index_seconds':index_seconds,'retrieval_seconds':retrieval_seconds,'fixed':fixed,'retrieved':out},indent=2)+'\n',encoding='utf8')
 print('Prepared demonstrations',round(time.monotonic()-start,2),'seconds')
if __name__=='__main__':prepare()
