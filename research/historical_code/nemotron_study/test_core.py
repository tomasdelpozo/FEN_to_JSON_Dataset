import unittest
from core import reference,evaluate,prompt,split_reasoning
FEN='rn1qk1nr/pb1p1pp1/1p1pp3/3P3p/2P1P3/P1N5/1P3PPP/R2QKBNR b KQkq - 0 9'
class Validation(unittest.TestCase):
 def setUp(self):self.ref=reference(FEN)
 def test_board(self):self.assertEqual(self.ref['board']['h5'],'p');self.assertNotIn('g5',self.ref['board']);self.assertEqual(self.ref['castling'],'KQkq')
 def test_structural_semantic(self):
  import json
  good=json.dumps(self.ref);self.assertTrue(evaluate(good,self.ref)['fully_correct'])
  x=dict(self.ref);x['board']=dict(x['board']);x['board']['g5']=x['board'].pop('h5');x['castling']='KQ'
  r=evaluate(json.dumps(x),self.ref);self.assertFalse(r['semantic_correct']);self.assertTrue(r['schema_correct']);self.assertEqual(r['board_metrics']['possible_misplaced_same_symbol'],1);self.assertFalse(r['fields']['castling'])
 def test_invalid_and_truncated_not_six_errors(self):
  self.assertFalse(evaluate('{',self.ref)['evaluable']);self.assertNotIn('fields',evaluate('{',self.ref))
  self.assertIsNone(evaluate('{',self.ref,True)['strict_json'])
 def test_reasoning(self):
  reason,final,mode=split_reasoning('<think>private</think>{"a":1}');self.assertEqual((reason,final,mode),('private','{"a":1}','tagged'))
  self.assertIsNone(split_reasoning('<think>unfinished')[1])
  self.assertEqual(split_reasoning('<|channel>thought\nreason<channel|>{\"x\":1}'),('\nreason','{\"x\":1}','nemotron_thought_channel'))
 def test_zero_shot_and_nested_examples(self):
  examples=[{'fen':'demo'+str(i),'reference':self.ref} for i in range(5)]
  self.assertNotIn('demo0',prompt(FEN,0,'direct',examples));self.assertIn('demo0',prompt(FEN,1,'direct',examples));self.assertNotIn('demo1',prompt(FEN,1,'direct',examples));self.assertIn('demo4',prompt(FEN,5,'guided',examples))
if __name__=='__main__':unittest.main()
