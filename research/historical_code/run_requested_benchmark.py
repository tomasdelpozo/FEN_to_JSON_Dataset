import lab,fen_benchmark as b
order=['Qwen2.5 1.5B','Qwen2.5 7B','DeepSeek R1 Distill Qwen 7B','Nemotron 3.5 Bolt E4B','SmolLM2 135M','Qwen2.5 14B']
models=[next(x for x in lab.catalog() if x['name']==n) for n in order]
cfg=b.make_config(lab,models,count=20,temps=(0.0,0.6),repeats=0,repeat_positions=0,seed=42,budget=1800,tokens=512)
cfg['repetitions_enabled']=False
cfg['fair_model_budget']=True
cfg['shared_gpu_policy']={'allow_shared_gpu':True,'minimum_free_mib':384,'impact':'not measured; throughput and energy may be affected'}
eid=b.new_exp(lab.conn,cfg);print('EXPERIMENT_ID',eid,flush=True)
lab.release_active();b.run(lab,eid)
