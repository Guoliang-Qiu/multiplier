"""Continue the original search, without resetting its deadline or trial count."""
import json,sys,time,pathlib
import numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).parent))
import search as S
m=json.loads(S.MANIFEST.read_text())
r=m['trials']
if len(r)>=80 or not S.available(120):sys.exit(0)
subset=S.SAMPLES[np.linspace(0,len(S.SAMPLES)-1,8192,dtype=np.int64)]
large=S.SAMPLES[np.linspace(0,len(S.SAMPLES)-1,65536,dtype=np.int64)]
# Keep the robust first deletion and expand to diverse low-column and sparse locations.
patterns=[([(4,1),(5,k)],[(4,'one'),(5,'one')]) for k in range(6)]
patterns += [ ([(4,1),(6,k)],[(4,'one'),(6,'one')]) for k in (0,2,4,6)]
for deletions,comp in patterns:
    if len(r)>=80 or not S.available(120):break
    i=len(r); folder=S.HERE/f'trial_{i:03d}';folder.mkdir(exist_ok=True)
    path=folder/'candidate.py';path.write_text(S.make_source(deletions,comp))
    try:
        c=S.load(path)._build_circuit();small=S.measure(c,subset)
        ent=dict(id=i,path=str(path),deletions=[list(k) for k in deletions],compensation=[list(k) for k in comp],observations=[v for _,v in comp],gate_cost=c.gatecost().total,partial_product_count=c.partial_product_count,subset_evm=small[0],seed=913006,budget_seconds=1800)
        if small[0]<-57.45 and S.available(100):ent['validation_evm']=S.measure(c,large)[0]
        r.append(ent);(folder/'metrics.json').write_text(json.dumps(ent,indent=2)+'\n');m['trials']=r;S.MANIFEST.write_text(json.dumps(m,indent=2)+'\n')
        print(i,ent['gate_cost'],ent['subset_evm'],ent.get('validation_evm'),flush=True)
    except Exception as e:
        print('failed',i,str(e),flush=True)
print('remaining',S.deadline-time.monotonic(),flush=True)
