"""Deterministic train-only structural retrieval, independent of embedding models."""
import json,time,heapq
from pathlib import Path
import chess

def features(fen):
 b=chess.Board(fen); squares=[b.piece_at(i).symbol() if b.piece_at(i) else None for i in chess.SQUARES]; counts={p:squares.count(p) for p in 'PNBRQKpnbrqk'}
 f=fen.split(); return squares,counts,f[1],f[2],f[3]!='-'
def distance(a,b):
 # Piece identities and locations dominate; metadata differences carry smaller weights.
 return sum(x!=y for x,y in zip(a[0],b[0]))+0.5*sum(abs(a[1][p]-b[1][p]) for p in a[1])+2*(a[2]!=b[2])+2*(a[3]!=b[3])+2*(a[4]!=b[4])
def retrieve(fen,train_path,k=2):
 if k<1: raise ValueError('k must be positive')
 t=time.perf_counter(); target=features(fen); candidates=[]
 with Path(train_path).open(encoding='utf-8') as f:
  for line_no,line in enumerate(f,1):
   row=json.loads(line)
   if row['fen'].split()[0]==fen.split()[0]: continue
   candidates.append((distance(target,features(row['fen'])),line_no,row))
 best=heapq.nsmallest(k,candidates,key=lambda x:(x[0],x[1]))
 if len(best)!=k: raise ValueError('not enough training candidates')
 return [{'source_id':f'train:{i}','distance':d,'fen':r['fen'],'json':r['json']} for d,i,r in best],time.perf_counter()-t
