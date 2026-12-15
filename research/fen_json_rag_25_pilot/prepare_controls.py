"""Prepare a fixed five-example control, from previously documented train rows."""
import json,sys
from pathlib import Path
HOME=Path.home();ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(HOME/'fen-json-rag-20261120'))
from prepare_demonstrations import TRAIN,EXPECTED,hashfile,features
pilot=json.loads((ROOT/'pilot.json').read_text());ids=[23947,62008,15637,33363,40283];fixed={}
if hashfile(TRAIN)!=EXPECTED:raise RuntimeError('Training split hash mismatch')
with TRAIN.open(encoding='utf8') as f:
 for n,line in enumerate(f,1):
  if n in ids:
   x=json.loads(line);fields=x['fen'].split();ref={'board':features(x['fen'])[0],'turn':fields[1],'castling':fields[2],'en_passant':fields[3],'halfmove_clock':int(fields[4]),'fullmove_number':int(fields[5])}
   if ref!=x['json']:raise ValueError('Training reference mismatch')
   if any(p['fen'].split()[0]==fields[0] for p in pilot['positions']):raise ValueError('Fixed example shares a board with an evaluation position')
   fixed[n]={'source_id':f'train:{n}',**x}
if len(fixed)!=5:raise ValueError('Missing fixed example')
path=ROOT/'control_fixed_examples.json'
if path.exists():raise SystemExit('Control file exists; refusing overwrite')
path.write_text(json.dumps({'selection':'five fixed training examples used in prior Nemotron validation study; chosen independently of this pilot; identical for all five positions','examples':[fixed[i] for i in ids]},indent=2)+'\n',encoding='utf8');print('Prepared five fixed training examples',flush=True)
