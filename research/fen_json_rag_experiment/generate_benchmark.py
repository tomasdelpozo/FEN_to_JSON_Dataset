import json, random, hashlib, sys
from pathlib import Path
root=Path(__file__).resolve().parents[2]
out=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'scripts'))
from fen_to_json import fen_to_json
import chess
load=lambda p:[json.loads(x) for x in p.open(encoding='utf8')]
train=load(root/'data/processed/train.jsonl'); test=load(root/'data/processed/test.jsonl')
trainboards={x['fen'].split()[0] for x in train}; eligible=[]
for i,r in enumerate(test,1):
 f=r['fen']; b=chess.Board(f)
 if f.split()[0] not in trainboards:
  eligible.append((i,r,len(b.piece_map())))
rng=random.Random(20261120); chosen=[]
def pick(candidates,n):
 pool=[x for x in candidates if x[0] not in {y[0] for y in chosen}]; rng.shuffle(pool); chosen.extend(pool[:n]); assert len(pool)>=n
# Intentionally enrich for rare EP positions; remaining positions span piece counts and castling.
pick([x for x in eligible if x[1]['fen'].split()[3]!='-'],4)
for lo,hi in [(2,12),(13,20),(21,27),(28,32)]: pick([x for x in eligible if lo<=x[2]<=hi],4)
assert len(chosen)==20
fens=[]; truth={}; positions=[]
for n,(line,r,pieces) in enumerate(chosen,1):
 id=f'FEN_{n:03}'; f=r['fen']; target=fen_to_json(f); assert target==r['json']; fens.append({'id':id,'fen':f}); truth[id]=target
 positions.append({'id':id,'test_line_1based':line,'fen':f,'pieces':pieces,'turn':target['turn'],'castling':target['castling'],'en_passant':target['en_passant']})
def write(name,obj): (out/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
write('benchmark_fens.json',fens); write('benchmark_ground_truth.json',truth)
write('benchmark_metadata.json',{'version':'1.0','dataset_test_path':str(root/'data/processed/test.jsonl'),'dataset_test_sha256':hashlib.sha256((root/'data/processed/test.jsonl').read_bytes()).hexdigest(),'dataset_train_sha256':hashlib.sha256((root/'data/processed/train.jsonl').read_bytes()).hexdigest(),'source':'Lichess rated standard games January 2013, game-separated dataset','sampling':'Seed 20261120; exclude test board placements present in training, randomly select 4 en passant positions then 4 each in piece-count ranges 2-12, 13-20, 21-27, 28-32, without replacement. Enriched sample, not representative.','reference':'project fen_to_json.py using python-chess; checked equal to dataset target','schema':{'board':'object of occupied square to case-sensitive FEN piece symbol','turn':'w or b','castling':'canonical KQkq subsequence or -','en_passant':'square or -','halfmove_clock':'integer','fullmove_number':'integer'},'positions':positions})
instructions='''Convert each FEN to its exact JSON representation. Return JSON only, without Markdown or explanations. Return one top-level object with key "results", whose value is an array of objects {"id":"FEN_001","json":{...}}; include each requested ID exactly once.\n\nEach json object has exactly these six keys: board, turn, castling, en_passant, halfmove_clock, fullmove_number. board is an object mapping each OCCUPIED square (e.g. "a8") to its one-character FEN piece symbol; omit empty squares. Uppercase pieces are white and lowercase pieces are black. Read ranks from 8 down to 1, files a to h; digits skip that many empty squares. turn is the FEN active-color field ("w" or "b"); castling is the FEN castling field exactly, including "-"; en_passant is the FEN target field exactly, including "-", even if no capture is legal. The two clocks are JSON integers copied from the final two FEN fields. Do not infer moves or alter the position.\n\n'''
text=instructions+'Positions:\n'+'\n'.join(x['id']+' '+x['fen'] for x in fens)+'\n'
(out/'Online_Models_FEN_JSON_Benchmark.txt').write_text(text,encoding='utf8')
(out/'Online_Results_Import_Instructions.txt').write_text('Submit Online_Models_FEN_JSON_Benchmark.txt unchanged to each model in a fresh conversation. Save each complete raw JSON response separately, recording provider, exact model/version, date, and any relevant settings. Do not send benchmark_ground_truth.json. If a response is truncated, retain it and document the failure; do not silently fill missing IDs. Final import tooling is pending.\n',encoding='utf8')
print('Generated',len(fens),'positions; parser chess',chess.__version__)
