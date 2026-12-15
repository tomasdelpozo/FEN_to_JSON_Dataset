"""Strict FEN benchmark scoring. Duplicate JSON keys and non-finite numbers rejected."""
import json,re
FIELDS=('board','turn','castling','en_passant','halfmove_clock','fullmove_number')
def pairs(items):
 d={}
 for k,v in items:
  if k in d: raise ValueError('duplicate JSON key: '+k)
  d[k]=v
 return d
def parse(text):
 def bad(x): raise ValueError('non-finite number: '+x)
 return json.loads(text,object_pairs_hook=pairs,parse_constant=bad)
def schema(x):
 if type(x)!=dict or set(x)!=set(FIELDS): return False
 b=x['board']
 return (type(b)==dict and all(type(k)==str and re.fullmatch('[a-h][1-8]',k) and type(v)==str and v in 'PNBRQKpnbrqk' and len(v)==1 for k,v in b.items()) and type(x['turn'])==str and x['turn'] in ('w','b') and type(x['castling'])==str and bool(re.fullmatch(r'-|K?Q?k?q?',x['castling'])) and bool(x['castling']) and type(x['en_passant'])==str and bool(re.fullmatch(r'-|[a-h][36]',x['en_passant'])) and type(x['halfmove_clock'])==int and x['halfmove_clock']>=0 and type(x['fullmove_number'])==int and x['fullmove_number']>=1)
def score(x,ref):
 valid=schema(x); incorrect=[k for k in FIELDS if type(x)!=dict or k not in x or type(x[k])!=type(ref[k]) or x[k]!=ref[k]]
 board=x.get('board') if type(x)==dict else None
 errors=None if type(board)!=dict else sum(board.get(s)!=ref['board'].get(s) for s in set(board)|set(ref['board']))
 return {'schema_valid':valid,'exact_match':valid and not incorrect,'board_match':type(board)==dict and board==ref['board'],'piece_square_errors':errors,'incorrect_fields':incorrect}
