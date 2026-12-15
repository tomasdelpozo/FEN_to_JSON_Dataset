import json, re
FIELDS=('board','turn','castling','en_passant','halfmove_clock','fullmove_number')

def _pairs(pairs):
 d={}
 for k,v in pairs:
  if k in d: raise ValueError('duplicate key: '+k)
  d[k]=v
 return d

def parse_json(s):
 return json.loads(s,object_pairs_hook=_pairs,parse_constant=lambda s: (_ for _ in ()).throw(ValueError('non-finite number')))

def valid_schema(v):
 if type(v) is not dict or set(v)!=set(FIELDS): return False
 b=v['board']
 if type(b) is not dict or any(not re.fullmatch('[a-h][1-8]',str(k)) or type(p) is not str or len(p)!=1 or p not in 'PNBRQKpnbrqk' for k,p in b.items()): return False
 if v['turn'] not in ('w','b') or type(v['turn']) is not str: return False
 if type(v['castling']) is not str or not re.fullmatch(r'-|K?Q?k?q?',v['castling']) or not v['castling']: return False
 if type(v['en_passant']) is not str or not re.fullmatch(r'-|[a-h][36]',v['en_passant']): return False
 return type(v['halfmove_clock']) is int and v['halfmove_clock']>=0 and type(v['fullmove_number']) is int and v['fullmove_number']>=1

def evaluate(raw,ref):
 # A reasoning segment is retained, but only a whole, strictly formatted JSON answer passes format.
 reason=''; final=raw
 m=re.search(r'<think>(.*?)</think>',raw,re.S|re.I)
 if m: reason=m.group(1); final=(raw[:m.start()]+raw[m.end():]).strip()
 try: parsed=parse_json(final); valid=True
 except (ValueError,TypeError): parsed=None; valid=False
 extracted=False
 if not valid:
  fences=re.findall(r'```(?:json)?\s*([\s\S]*?)\s*```',final,re.I)
  if len(fences)==1:
   try: parsed=parse_json(fences[0]); extracted=True
   except (ValueError,TypeError): pass
 schema=(valid or extracted) and valid_schema(parsed)
 incorrect=[k for k in FIELDS if not isinstance(parsed,dict) or type(parsed.get(k)) is not type(ref[k]) or parsed.get(k)!=ref[k]]
 return {'valid_json':valid,'json_extracted':extracted,'strict_format':bool(valid and not m and raw.strip()==final.strip()),'schema_correct':bool(schema),'semantic_correct':bool(schema and not incorrect),'incorrect_fields':incorrect,'reasoning':reason,'parsed':parsed}
