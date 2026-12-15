import unittest,json,tempfile
from pathlib import Path
from evaluation import parse,score,schema
from retrieval import retrieve
class Checks(unittest.TestCase):
 def test_strict_json(self):
  for s in ('{"a":1,"a":2}','{"x":NaN}'):
   with self.assertRaises(ValueError): parse(s)
 def test_schema_and_types(self):
  x={'board':{'e1':'K'},'turn':'w','castling':'-','en_passant':'-','halfmove_clock':0,'fullmove_number':1}
  self.assertTrue(schema(x)); self.assertTrue(score(x,x)['exact_match']); y={**x,'halfmove_clock':False}; self.assertFalse(schema(y)); self.assertFalse(score(y,x)['exact_match'])
  y={**x,'board':{'e2':'K'}}; self.assertEqual(score(y,x)['piece_square_errors'],2)
 def test_retrieval_excludes_same_board(self):
  f='8/8/8/8/8/8/4K3/7k w - - 0 1'; g='8/8/8/8/8/8/3K4/7k w - - 0 1'
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'train.jsonl'; p.write_text('\n'.join(json.dumps({'fen':x,'json':{}}) for x in [f,g]),encoding='utf8'); examples,_=retrieve(f,p,1); self.assertEqual(examples[0]['source_id'],'train:2')
if __name__=='__main__': unittest.main()
