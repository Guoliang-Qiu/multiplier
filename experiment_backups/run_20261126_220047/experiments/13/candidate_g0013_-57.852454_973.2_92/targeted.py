"""Deadline-preserving targeted beam and hill search on the fixed workload."""
import json, pathlib, time, random, importlib.util
import numpy as np
R=pathlib.Path('/home/guoliang/multiplier');H=R/'experiments/13/candidate_g0013_0002';D=json.loads((H/'deadline.json').read_text())['deadline_monotonic'];rng=random.Random(130002)
s=importlib.util.spec_from_file_location('parent',H/'parent.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
class T(m.Candidate):
    deletion=(); bits=()
    def _product_columns(self,a,b,c,d,zero,one):
        cols=super()._product_columns(a,b,c,d,zero,one);orig={(k,j):n for k,bucket in enumerate(cols) for j,n in enumerate(bucket)}
        for k,j in sorted(self.deletion,reverse=True):del cols[k][j]
        for k,b in self.bits:cols[k].append(one if b=='one' else orig[b])
        return cols
p=m.Candidate();a,b,c,d,z,o=p.setup();cols=p._product_columns(a,b,c,d,z,o)
slots=[(k,j) for k in range(4,11) for j,n in enumerate(cols[k]) if n!=o]
work=np.load(R/'stimulus.npy',mmap_mode='r');small=np.asarray(work[::512],dtype=np.int64);large=np.asarray(work[::32],dtype=np.int64)
def measure(c,rows):
    ref=(rows[:,0]*rows[:,1]+rows[:,2]*rows[:,3])/128
    raw=np.asarray(c.simulate_many(rows.tolist()))
    return float(20*np.log10(np.linalg.norm(ref-np.floor(raw/128+.5))/np.linalg.norm(ref)))
manifest=json.loads((H/'manifest.json').read_text());count=manifest['trial_count'];seen=set(tuple(tuple(s) for s in x['deletion_slots']) for x in manifest['trials'])
best=None
for x in manifest['trials']:
    if x.get('validation_evm_db') is not None and x['validation_evm_db']< -57.6 and x['gate_cost']<973.2 and x['partial_product_count']<92:best=x

def attempt(deletion):
    global count,best
    deletion=tuple(sorted(set(deletion)))
    if not deletion or len(deletion)>24 or deletion in seen or count>=80 or time.monotonic()>D-90:return None
    seen.add(deletion);count+=1
    choices=[()]+[((k,'one'),) for k in range(4,11)]
    # Expensive selection is confined to low weights and sparse high-column sets.
    if len(deletion)<=3:
        choices += [((k,s),) for k in (4,5,6) for s in slots if s not in deletion and s[0] in (4,5,6)]
    winning=None
    for bits in choices:
        if time.monotonic()>D-90:break
        T.deletion=deletion;T.bits=bits
        try:
            c=T()._build_circuit(); cost=c.gatecost().total
            if cost>=973.2 or c.partial_product_count>=92:continue
            v=measure(c,small)
            if winning is None or v<winning[0]:winning=(v,bits,c,cost)
        except (AssertionError,ValueError):continue
    if winning is None:return None
    v,bits,c,cost=winning
    val=measure(c,large) if v< -57.4 and time.monotonic()<D-90 else None
    trial={'deletion_slots':deletion,'observations':[bit for k,bit in bits if bit!='one'],'compensation':bits,'seed':130002,'subset_evm_db':v,'validation_evm_db':val,'gate_cost':cost,'partial_product_count':c.partial_product_count,'proxy_score':v+.004*(cost-973.2)}
    folder=H/f'trial_{count:03d}';folder.mkdir(exist_ok=True);(folder/'metrics.json').write_text(json.dumps(trial,indent=2)+'\n');manifest['trials'].append(trial)
    if val is not None and val< -57.6 and (best is None or (val+.004*(cost-973.2)) < best['validation_evm_db']+.004*(best['gate_cost']-973.2)):
        best=trial;manifest['best']=trial;(H/'shortlist.json').write_text(json.dumps(trial,indent=2)+'\n')
    manifest['trial_count']=count;(H/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(count,deletion,bits,round(v,4),val,cost,flush=True)
    return trial

# Screen all eligible single slots, and expand from the top accurate, low-cost seeds.
single=[]
for slot in slots:
    if time.monotonic()>D-90 or count>=80:break
    outcome=attempt((slot,))
    if outcome:single.append(outcome)
single.sort(key=lambda x:x['proxy_score'])
for trial in single[:8]:
    if time.monotonic()>D-90 or count>=80:break
    for slot in slots:
        if time.monotonic()>D-90 or count>=80:break
        attempt(tuple(tuple(s) for s in trial['deletion_slots'])+(slot,))
manifest['stopped_monotonic']=time.monotonic();manifest['trial_count']=count
(H/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
