import unittest
from types import SimpleNamespace
from unittest.mock import patch
import chat_improved as c
class Tests(unittest.TestCase):
 def test_multiline_exact(self):
  lines=iter(['  first  ','','\tindented  ','línea ñ','/send'])
  self.assertEqual(c.read_message(lambda _:next(lines)),'  first  \n\n\tindented  \nlínea ñ')
 def test_legacy_multiline(self):
  lines=iter(['/multi',' one ','two','/end'])
  self.assertEqual(c.read_message(lambda _:next(lines)),' one \ntwo')
 def test_short_and_command(self):
  self.assertEqual(c.read_message(lambda _:'/short  hi  '),' hi  ')
  self.assertEqual(c.read_message(lambda _:'/new'),'/new')
 def test_hf_history_and_context(self):
  seen=[]
  class Tok:
   def apply_chat_template(self,messages,**kw):seen.append(messages);return 'formatted'
   def __call__(self,s,**kw):return {'input_ids':SimpleNamespace(shape=(1,101))}
  m={'backend':'hf'}; model=SimpleNamespace(config=SimpleNamespace(max_position_embeddings=8192));messages=[{'role':'user','content':'first\nsecond'},{'role':'assistant','content':'ok'},{'role':'user','content':'  next  '}]
  result=c.preflight(m,Tok(),model,messages,{'tokens':4096,'context':8192})
  self.assertEqual(result['input_tokens'],101);self.assertEqual(result['output_limit'],4096);self.assertEqual(seen[0],messages)
  with self.assertRaises(c.ChatError):c.preflight(m,Tok(),model,messages,{'tokens':4096,'context':4096})
 def test_new_conversation_keeps_model_and_clears_history(self):
  histories=[];saved=[]
  fake=SimpleNamespace(say=lambda *a:None,save_chat=lambda cid,m,msg:saved.append((cid,list(msg))),record=lambda *a,**k:None)
  inputs=iter(['first','/new','second','/menu'])
  def gen(lab,m,tok,model,messages,settings):
   histories.append([dict(x) for x in messages]);return 'answer',{'input_tokens':1,'output_tokens':1,'output_limit':4096,'finish_reason':'eos'}
  with patch.object(c,'read_message',side_effect=lambda:next(inputs)),patch.object(c,'load_chat',return_value=('tok','loaded',0)) as load,patch.object(c,'generate',side_effect=gen):
   c.chat(fake,{'backend':'hf','name':'model'})
  self.assertEqual(len(histories),2);self.assertEqual(histories[0],[{'role':'user','content':'first'}]);self.assertEqual(histories[1],[{'role':'user','content':'second'}]);self.assertEqual(load.call_count,1)
  self.assertNotEqual(saved[0][0],saved[-1][0])
 def test_gguf_uses_template_and_tokenizer(self):
  calls=[]
  def request(server,path,data):
   calls.append((path,data));return {'prompt':'PROMPT'} if path=='/apply-template' else {'tokens':[1,2,3]}
  with patch.object(c,'request',request):
   result=c.preflight({'backend':'gguf'},None,SimpleNamespace(ctx=8192),[{'role':'user','content':'a\nb'}],{'tokens':4096,'context':8192})
  self.assertEqual(result['input_tokens'],3);self.assertEqual(calls[0][1]['messages'][0]['content'],'a\nb');self.assertEqual(calls[1][1]['content'],'PROMPT')
if __name__=='__main__':unittest.main()
