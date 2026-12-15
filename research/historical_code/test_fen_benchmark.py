import unittest, json, io, sys
from fen_validation import evaluate
from fen_benchmark import consistency, jobs, gpu_guard, GPUBusy, worker
from unittest.mock import patch
from types import SimpleNamespace
REF={'board':{'a8':'k','h1':'K'},'turn':'w','castling':'-','en_passant':'-','halfmove_clock':0,'fullmove_number':1}
class Validation(unittest.TestCase):
 def test_correct_and_reordered(self):
  r=evaluate(json.dumps(REF,sort_keys=True),REF);self.assertTrue(r['semantic_correct']);self.assertTrue(r['strict_format'])
 def test_reasoning_separate_and_strict(self):
  r=evaluate('<think>work</think>'+json.dumps(REF),REF);self.assertEqual(r['reasoning'],'work');self.assertTrue(r['semantic_correct']);self.assertFalse(r['strict_format'])
 def test_bad_extra_wrong_duplicate(self):
  for raw in ('{"turn":"w","turn":"b"}',json.dumps(dict(REF,other=1)),json.dumps(dict(REF,halfmove_clock=True))):
   self.assertFalse(evaluate(raw,REF)['semantic_correct'])
 def test_incorrect_consistency_is_not_accuracy(self):
  ref=dict(REF,turn='b');v=evaluate(json.dumps(REF),ref)
  rows=[dict(v,model='x',position_id=1,temperature=0,answer='a') for _ in range(3)]
  c=consistency(rows)[0];self.assertEqual(c['consistency_percent'],100);self.assertEqual(c['correct_count'],0)
 def test_worker_seeds_and_prompt(self):
  calls=[]
  class Model:
   def close(self): pass
  fake=SimpleNamespace(cached=lambda repo:True,engine_load=lambda model:(None,Model(),1.25),generate=lambda model,tok,obj,messages,cfg:(calls.append((messages,cfg)) or ('{}',{'total_s':1})))
  script='\n'.join([json.dumps({'model':{'name':'fake','repo':'fake/repo','backend':'gguf'}}),json.dumps({'fen':'test-fen','prompt':'STORED PROMPT test-fen','temp':0.6,'tokens':512,'context':4096,'seed':123})])+'\n'
  out=io.StringIO()
  with patch.dict(sys.modules,{'lab':fake}), patch('sys.stdin',io.StringIO(script)), patch('sys.stdout',out): worker()
  lines=[json.loads(x) for x in out.getvalue().splitlines()]
  self.assertTrue(lines[0]['ready']); self.assertEqual(lines[1]['answer'],'{}')
  self.assertEqual(calls[0][1]['seed'],123); self.assertEqual(calls[0][0][0]['content'],'STORED PROMPT test-fen')
 def test_gpu_guard_rejects_other_users(self):
  import pynvml
  with patch.object(pynvml,'nvmlInit'), patch.object(pynvml,'nvmlShutdown'), patch.object(pynvml,'nvmlDeviceGetHandleByIndex'), patch.object(pynvml,'nvmlDeviceGetComputeRunningProcesses',return_value=[SimpleNamespace(pid=123)]), patch('fen_benchmark.os.stat',return_value=SimpleNamespace(st_uid=12345)), patch('fen_benchmark.os.getuid',return_value=999):
   with self.assertRaises(GPUBusy): gpu_guard()
 def test_plan(self):
  c={'positions':[{'id':1},{'id':2}],'temperatures':[0,.6],'repeat_ids':[1],'repeats':3,'repetitions_enabled':True}
  self.assertEqual(len(list(jobs(c,{}))),10)
if __name__=='__main__':unittest.main()
