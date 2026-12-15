import datetime
import lab,fen_benchmark as b
eid='eeee1853-77ad-4e04-aa34-91e8d9702e9d'
cfg,status=b.get(lab.conn,eid)
start=datetime.datetime.fromisoformat(cfg['created_utc'])
remaining=max(1,1800-(datetime.datetime.now(datetime.timezone.utc)-start).total_seconds())
free=lab.resources().get('vram_free_gib',0)
m=next(m for m in cfg['models'] if m['name']=='Qwen2.5 14B')
required=m['size']*.7+1.2+.35
if free<required:
 cfg.setdefault('model_errors',{})[m['name']]=f'Not started: estimated VRAM {required:.2f} GiB including margin; {free:.2f} GiB free at preflight.'
 b.state(lab.conn,eid,status,cfg)
print(f'Resuming Nemotron only; remaining original 30-minute budget: {remaining:.0f}s',flush=True)
b.run(lab,eid,only_models={'Nemotron 3.5 Bolt E4B'},budget_override=remaining)
