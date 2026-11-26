"""Verify every search finalist with the authoritative full evaluator and cost CLI."""
import json,os,subprocess,sys
from pathlib import Path
root=Path('/home/guoliang/multiplier')
exp=root/'experiments/3/candidate_g0003_0007'
p=exp/'search_manifest.json'
m=json.loads(p.read_text())
env=dict(os.environ,OPEN_QUESTION_SOLVER_ROOT='/home/guoliang/open_question_solver')
for i in m['finalists']:
    path=exp/'trials'/f'{i:03d}'/'candidate.py'
    t=m['trials'][i]
    if 'full_evm_db' in t:continue
    cost=subprocess.run([sys.executable,str(root/'gate_cost.py'),str(path)],capture_output=True,text=True,check=True,env=env)
    result=subprocess.run([sys.executable,str(root/'eval.py'),str(path),'--stimulus-file',str(root/'stimulus.npy')],capture_output=True,text=True,check=True,env=env)
    t['complete_gate_cost']=json.loads(cost.stdout)
    t['complete_eval']=json.loads(result.stdout)
    t['full_evm_db']=t['complete_eval']['evm_db']
    p.write_text(json.dumps(m,indent=2))
    print(i,t['complete_gate_cost']['gate_cost'],t['full_evm_db'],t['partial_product_count'],flush=True)
