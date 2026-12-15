"""Deterministic reference, prompt generation and structured FEN metrics."""
import json,re,collections,hashlib
FIELDS=('board','turn','castling','en_passant','halfmove_clock','fullmove_number')
DIRECT='Convert the FEN into exactly one JSON object with keys board, turn, castling, en_passant, halfmove_clock, fullmove_number. The board maps occupied squares to FEN piece symbols. Preserve the other FEN fields; clocks are integers. Output only valid JSON, no markdown or explanation.'
GUIDED='Convert the FEN into exactly one JSON object with keys board, turn, castling, en_passant, halfmove_clock, fullmove_number. Read the first FEN field rank by rank from rank 8 down to rank 1; within each rank advance from file a to h. A digit advances that many empty squares. For every piece letter, add the current coordinate to board and use the same single letter, preserving case. Do not include empty squares. Copy the next three FEN fields exactly as strings to turn, castling and en_passant, including "-". Convert the last two fields to integer halfmove_clock and fullmove_number. Output only valid JSON, no markdown or explanation.'

def reference(fen):
 parts=fen.split()
 if len(parts)!=6:raise ValueError('FEN must contain six fields')
 placement,turn,castling,ep,h,f=parts;ranks=placement.split('/')
 if len(ranks)!=8:raise ValueError('Invalid rank count')
 board={}
 for rank,row in zip(range(8,0,-1),ranks):
  file=0
  for ch in row:
   if ch in '12345678':file+=int(ch)
   elif ch in 'PNBRQKpnbrqk' and file<8:board['abcdefgh'[file]+str(rank)]=ch;file+=1
   else:raise ValueError('Invalid piece placement')
  if file!=8:raise ValueError('Invalid rank length')
 if turn not in ('w','b') or not re.fullmatch(r'-|K?Q?k?q?',castling) or not castling or not re.fullmatch(r'-|[a-h][36]',ep):raise ValueError('Invalid metadata')
 if not re.fullmatch(r'0|[1-9][0-9]*',h) or not re.fullmatch(r'[1-9][0-9]*',f):raise ValueError('Invalid counters')
 return {'board':board,'turn':turn,'castling':castling,'en_passant':ep,'halfmove_clock':int(h),'fullmove_number':int(f)}

def prompt(fen,shots,instruction,examples):
 text=DIRECT if instruction=='direct' else GUIDED
 for row in examples[:shots]:text+='\n\nExample\nFEN: '+row['fen']+'\nJSON: '+json.dumps(row['reference'],ensure_ascii=False,separators=(',',':'))
 return text+'\n\nNow convert this FEN:\n'+fen+'\nJSON:'

def strict_pairs(pairs):
 d={}
 for k,v in pairs:
  if k in d:raise ValueError('Duplicate key: '+k)
  d[k]=v
 return d

def parse(text):return json.loads(text,object_pairs_hook=strict_pairs,parse_constant=lambda x:(_ for _ in ()).throw(ValueError('nonfinite number')))

def split_reasoning(raw):
 # Preserve raw separately; never manufacture a final answer if no closing marker exists.
 if raw.startswith('<|channel>thought'):
  tail=raw[len('<|channel>thought'):]
  if '<channel|>' not in tail:return tail,None,'unclosed_nemotron_thought'
  reason,final=tail.split('<channel|>',1)
  return reason,final.strip(),'nemotron_thought_channel'
 for left,right in (('<think>','</think>'),('<|think|>','<|/think|>')):
  if left in raw:
   before,tail=raw.split(left,1)
   if right not in tail:return tail,None,'unclosed_reasoning'
   reason,after=tail.split(right,1);return reason,(before+after).strip(),'tagged'
 return None,raw,'no_visible_markers'

def schema_errors(x):
 if type(x) is not dict:return ['root must be an object']
 errs=[]
 if set(x)!=set(FIELDS):errs.append('exact top-level keys')
 b=x.get('board')
 if type(b) is not dict:errs.append('board type')
 elif any(type(k) is not str or not re.fullmatch('[a-h][1-8]',k) or type(v) is not str or len(v)!=1 or v not in 'PNBRQKpnbrqk' for k,v in b.items()):errs.append('board squares/symbols')
 if type(x.get('turn')) is not str or x.get('turn') not in ('w','b'):errs.append('turn')
 if type(x.get('castling')) is not str or not re.fullmatch(r'-|K?Q?k?q?',x.get('castling','')) or not x.get('castling'):errs.append('castling')
 if type(x.get('en_passant')) is not str or not re.fullmatch(r'-|[a-h][36]',x.get('en_passant','')):errs.append('en_passant')
 if type(x.get('halfmove_clock')) is not int or x.get('halfmove_clock',-1)<0:errs.append('halfmove_clock')
 if type(x.get('fullmove_number')) is not int or x.get('fullmove_number',0)<1:errs.append('fullmove_number')
 return errs

def evaluate(final,ref,incomplete=False):
 if final is None:return {'evaluable':False,'strict_json':None,'status':'no final answer'}
 try:obj=parse(final);strict=True;extracted=False
 except (ValueError,TypeError):
  obj=None;strict=False;extracted=False
  blocks=re.findall(r'```(?:json)?\s*([\s\S]*?)\s*```',final,re.I)
  if len(blocks)==1:
   try:obj=parse(blocks[0]);extracted=True
   except (ValueError,TypeError):pass
 if obj is None:return {'evaluable':False,'strict_json':False if not incomplete else None,'status':'incomplete' if incomplete else 'invalid JSON','extracted':False}
 errors=schema_errors(obj);fields={}
 for k in FIELDS:
  fields[k]=(type(obj.get(k)) is type(ref[k]) and obj.get(k)==ref[k]) if isinstance(obj,dict) and k in obj else None
 # Do not infer missing fields from an incomplete response.
 if incomplete:fields={k:(v if v is True else None) for k,v in fields.items()}
 b=obj.get('board') if isinstance(obj,dict) else None;board_stats=None
 if type(b) is dict and not incomplete:
  expected=ref['board'];missing={k:v for k,v in expected.items() if k not in b};extra={k:v for k,v in b.items() if k not in expected};wrong={k:{'expected':expected[k],'actual':b[k]} for k in expected.keys() & b.keys() if b[k]!=expected[k]}
  m=collections.Counter(missing.values());e=collections.Counter(v for v in extra.values() if isinstance(v,str))
  colors=sum(isinstance(x['actual'],str) and len(x['actual'])==1 and x['actual'].swapcase()==x['expected'] for x in wrong.values())
  board_stats={'correctly_placed':sum(b.get(k)==v for k,v in expected.items()),'missing':missing,'extra':extra,'wrong_piece':wrong,'opposite_color_same_square':colors,'possible_misplaced_same_symbol':sum(min(n,e[k]) for k,n in m.items())}
 sem=all(fields[k] is True for k in FIELDS) if not incomplete else None
 return {'evaluable':True,'strict_json':strict,'extracted':extracted,'schema_correct':not errors if not incomplete else None,'schema_errors':errors if not incomplete else None,'fields':fields,'semantic_correct':sem,'fully_correct':bool(strict and not errors and sem) if not incomplete else None,'board_metrics':board_stats,'canonical':json.dumps(obj,sort_keys=True,separators=(',',':'),ensure_ascii=False),'status':'complete' if not incomplete else 'incomplete'}

def ident(*args):return hashlib.sha256('|'.join(map(str,args)).encode()).hexdigest()[:20]
