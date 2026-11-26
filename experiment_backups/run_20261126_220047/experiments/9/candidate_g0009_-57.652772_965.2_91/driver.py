"""Continue the original persisted deterministic wide deletion search (seed 901)."""
import importlib.util
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, '/home/guoliang/open_question_solver')
from eval import load_stimulus
from search import check, remaining, deadline, start
PARENT = HERE / 'parent.py'
STIM = ROOT / 'stimulus.npy'
MANIFEST = HERE / 'manifest.json'
parent_src = PARENT.read_text()
assert parent_src.count('        return columns') == 2
spec = importlib.util.spec_from_file_location('frozen_parent_wide', PARENT)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
parent = mod.Candidate()
a,b,c,d,z,o = parent.setup()
columns = parent._product_columns(a,b,c,d,z,o)
slots = [(col,pos,node) for col in range(4,11) for pos,node in enumerate(columns[col]) if node not in (z,o)]
assert sum(map(len, columns)) == 91
samples = load_stimulus(STIM,num_inputs=4)
indices = np.arange(0,len(samples), 131, dtype=np.int64)[:8192]
sub = samples[indices]
# Evaluate the original pre-compression semantic signals on the configured stimulus.
val = [None]*len(parent.nodes)
N=len(sub)
for i,node in enumerate(parent.nodes):
    kind=node.kind
    if kind=='ZERO': x=np.zeros(N,dtype=np.uint8)
    elif kind=='ONE': x=np.ones(N,dtype=np.uint8)
    elif kind.startswith('IN_'):
        bus='ABCD'.index(kind[-1]); bit=i-parent.input_ids[bus*9]
        x=((sub[:,bus] >> bit)&1).astype(np.uint8)
    else:
        v=[val[j] for j in node.inputs]
        if kind=='AND': x=v[0]&v[1]
        elif kind=='OR': x=v[0]|v[1]
        elif kind=='XOR': x=v[0]^v[1]
        elif kind=='NOT': x=1^v[0]
        elif kind=='MUX_XOR': x=v[4]^((v[0]&v[1])|(v[2]&v[3]))
        else: raise ValueError(kind)
    val[i]=x
parent_full=mod.build_circuit()
raw=np.array(parent_full.simulate_many(sub.tolist()),dtype=np.int64)
ref=(sub[:,0]*sub[:,1]+sub[:,2]*sub[:,3]).astype(np.float64)
# Error is in raw integer units: final output quantizes at raw / 128.
def loss(delta):
    q=np.floor((raw+delta)/128+.5)
    r=ref/128-q
    return float(np.mean(r*r))
base_loss=loss(0)
vec={(c,p):val[n].astype(np.int32)*(1<<c) for c,p,n in slots}
rng=random.Random(901)
# Existing semantic observations are freely available only if their gate cones survive.
obs=[]
for c,p,node in slots:
    if node not in obs:obs.append(node)
for bus in range(4):
    obs.extend(parent.input_ids[bus*9:bus*9+9])
obs=list(dict.fromkeys(obs))
# Rank local compensation options by rounded error, bias, fanin and slot overhead.
def correction_options(deleted, delta, max_options=2):
    deleted_nodes={next(n for c,p,n in slots if (c,p)==key) for key in deleted}
    retained=[n for n in obs if n not in deleted_nodes or n in parent.input_ids]
    residual=float(np.mean(delta))
    candidates=[]
    for col in range(4,11):
        weight=1<<col
        for node in retained:
            v=val[node].astype(np.int32)
            for inv in (False,True):
                signal=(1-v) if inv else v
                change=weight*signal
                score=loss(delta+change)+.00002*(1+inv)+.0000001*abs(float(np.mean(delta+change)))
                candidates.append((score,col,node,inv,change))
        candidates.append((loss(delta+weight)+.00002,col,o,False,weight))
    candidates.sort(key=lambda t:t[0])
    return candidates[:max_options]

def construct(deleted, corrections):
    lines=['        # Wide weighted deletion: original (column, position), descending per column.']
    for c,p in sorted(deleted,reverse=True): lines.append(f'        del columns[{c}][{p}]')
    for col,node,inv in corrections:
        source='one' if node==o else ('zero' if node==z else f'{node}')
        if inv: source=f'self._not({source})'
        lines.append(f'        columns[{col}].append({source})')
    old='        return columns\n\ndef build_circuit():'
    assert old in parent_src
    return parent_src.replace(old,'\n'.join(lines)+'\n        return columns\n\ndef build_circuit():')

record={'seed':901,'start':start,'deadline':deadline,'parent':{'gate_cost':965.2,'evm_db':-57.65277192275167,'partial_product_count':91},'original_columns':{str(c):[{'position':p,'node':n,'kind':parent.nodes[n].kind} for p,n in enumerate(columns[c])] for c in range(11)},'trials':[],'best':None}
if MANIFEST.exists():
    record=json.loads(MANIFEST.read_text())
seen={tuple(map(tuple,r['deleted'])) for r in record['trials']}
# Diverse contiguous, bias-ranked, repeated-node, sparse and random restart seeds.
rank=sorted(slots,key=lambda t:(abs(float(np.mean(vec[(t[0],t[1])]))), -t[0],t[1]))
bycolumn={c:[(cc,p) for cc,p,n in slots if cc==c] for c in range(4,11)}
ideas=[]
for c in range(4,11):
    for c2,p in bycolumn[c]: ideas.append(((c2,p),))
for n in (2,3,4,6,8,12,16,20,24):
    for direction in (True,False):
        sorted_slots=sorted(slots,key=lambda t:(t[0] if direction else -t[0],t[1]))
        ideas.append(tuple((c,p) for c,p,_ in sorted_slots[:n]))
    ideas.append(tuple((c,p) for c,p,_ in rank[:n]))
    for rep in range(4):
        sample=rng.sample(slots,min(n,len(slots)))
        ideas.append(tuple((c,p) for c,p,_ in sample))
for node in dict.fromkeys(n for c,p,n in slots):
    repeated=tuple((c,p) for c,p,n in slots if n==node)
    if len(repeated)>1:ideas.append(repeated)
# Seeded beam expansion and backward-pruned restarts on the signed weighted proxy.
beam=[tuple()]
for step in range(1,25):
    check()
    expansion=[]
    for old in beam:
        for c,p,n in rng.sample(slots,min(len(slots),18)):
            if (c,p) not in old:
                new=tuple(sorted((*old,(c,p))))
                d=-sum((vec[k] for k in new),np.zeros(N,dtype=np.int32))
                sc=loss(d)+.00000002*len(new)-.00000001*sum(1<<k[0] for k in new)
                expansion.append((sc,new))
    expansion.sort(key=lambda x:x[0])
    beam=[x[1] for x in expansion[:4]]
    if step in (2,4,6,8,12,16,20,24):ideas.extend(beam)
# Proxy first; screen with actual circuit only inside the fixed deadline.
scored=[]
for idea in ideas:
    check()
    deleted=tuple(sorted(set(idea)))
    if not deleted or len(deleted)>24 or deleted in seen:continue
    delta=-sum((vec[k] for k in deleted),np.zeros(N,dtype=np.int32))
    corrections=[]
    bestloss=loss(delta)
    for attempt in range(8):
        check()
        options=correction_options(deleted,delta,1)
        if not options or options[0][0]>=bestloss-.000005:break
        _,col,node,inv,change=options[0]
        corrections.append((col,node,inv));delta=delta+change;bestloss=loss(delta)
    # Only shortlist proxies near acceptable quantized error and with genuine slot savings.
    score=bestloss+.00003*len(corrections)-.00001*len(deleted)
    scored.append((score,deleted,corrections,bestloss))
scored.sort(key=lambda x:x[0])
# Retain diversity by deletion width, not just smallest error.
short=[]
for width in (1,2,3,4,6,8,12,16,20,24):
    subset=[r for r in scored if len(r[1])<=width and len(r[1])>max(0,width//2)]
    short.extend(subset[:5])
short.extend(scored[:15])
unique=[]
for item in short:
    if item[1] not in seen:
        unique.append(item);seen.add(item[1])
for score,deleted,corrections,proxy_loss in unique:
    if len(record['trials'])>=80 or remaining()<75:break
    check()
    trial=HERE/f'trial_{len(record["trials"]):03d}'
    trial.mkdir(exist_ok=True)
    source=trial/'candidate.py'
    source.write_text(construct(deleted,corrections))
    try:
        s=importlib.util.spec_from_file_location('candidate_trial_wide',source)
        m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
        circuit=m.build_circuit();circuit.validate()
        cost=float(circuit.gatecost().total)
        # Deterministic broad subset followed by larger validation subset.
        rsmall=np.array(circuit.simulate_many(sub.tolist()),dtype=np.int64)
        err=ref/128-np.floor(rsmall/128+.5)
        small=float(np.mean(err*err))
        validation=None
        if small <= base_loss*1.25 and (cost<965.2 or circuit.partial_product_count<91):
            idx=np.arange(0,len(samples),29,dtype=np.int64)[:36229]
            s2=samples[idx]
            r2=np.array(circuit.simulate_many(s2.tolist()),dtype=np.int64)
            e2=(s2[:,0]*s2[:,1]+s2[:,2]*s2[:,3])/128-np.floor(r2/128+.5)
            validation=float(np.mean(e2*e2))
        row={'source':str(source),'deleted':[list(k) for k in deleted], 'observations':[n for col,n,inv in corrections if n!=o], 'compensation':[{'column':col,'node':node,'invert':inv} for col,node,inv in corrections], 'proxy_score':score,'proxy_loss':proxy_loss,'subset_mse':small,'validation_mse':validation,'gate_cost':cost,'partial_product_count':circuit.partial_product_count}
        if validation is not None and validation <= base_loss*1.10 and cost <965.2 and circuit.partial_product_count<91 and remaining()>60:
            env=dict(os.environ,PYTHONPATH='/home/guoliang/open_question_solver')
            proc=subprocess.run([sys.executable,str(ROOT/'eval.py'),str(source),'--stimulus-file',str(STIM)],env=env,capture_output=True,text=True,timeout=min(55,max(1,remaining()-3)))
            if proc.returncode==0:
                row['full']=json.loads(proc.stdout)
                if row['full']['evm_db'] < -57.6 and not any(all(x<=y for x,y in zip(r['objectives'],(cost,row['full']['evm_db'],circuit.partial_product_count))) for r in json.loads((ROOT/'generations/pareto_archive/archive.json').read_text())['records']):
                    record['best']=row
            else:row['evaluation_error']=proc.stderr
        record['trials'].append(row)
        (trial/'result.json').write_text(json.dumps(row,indent=2)+'\n')
        MANIFEST.write_text(json.dumps(record,indent=2)+'\n')
        print(len(record['trials']),len(deleted),round(cost,1),circuit.partial_product_count,round(small,5),validation,row.get('full',{}).get('evm_db'),flush=True)
    except Exception as e:
        record['trials'].append({'deleted':[list(k) for k in deleted],'error':repr(e)})
        MANIFEST.write_text(json.dumps(record,indent=2)+'\n')
print('completed trials',len(record['trials']),'remaining',remaining(),'best',record['best'],flush=True)
