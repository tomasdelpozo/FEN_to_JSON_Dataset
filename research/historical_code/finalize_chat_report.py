import json,pathlib,hashlib
import run_chat_validation as run
out=pathlib.Path.home()/'.local/share/tfm-ai-lab/chat_validation/chat-validation-20261112T080741Z-bb4864'
data=json.loads((out/'results.json').read_text(encoding='utf-8'))
for r in data['results']:
 if r.get('answer') is not None:r['evaluation']=run.evaluate(r['answer'],r['metrics'],data['reference'])
data['evaluation_code_sha256']=hashlib.sha256(pathlib.Path(run.__file__).read_bytes()).hexdigest()
run.save(out,data);run.report(out,data)
print([(r['name'],r.get('evaluation')) for r in data['results']])
