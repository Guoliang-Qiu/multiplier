"""Second-stage deterministic observation and rounding-boundary compensation search."""
import json, time, sys, importlib.util
from pathlib import Path
import numpy as np
import search as base
from tools.circuit_kit.circuit.simulation import _simulate_packed_values
HERE=base.HERE; ROOT=base.ROOT; deadline=base.deadline
S=base.SAMPLES; records=base.trials
seed=130004
rng=np.random.default_rng(seed)
parent=base.PARENT
frozen=base.load(HERE/'parent.py')
original=json.loads((HERE/'original_columns.json').read_text())
base_del=tuple(tuple(p) for p in next(t for t in records if t['name']=='trial_039')['deletions'])

def source(deletions, compensation):
    anchor='        return all_columns\n\n    def _compress_columns(self):'
    assert parent.count(anchor)==1
    lines=['        # Observe original semantic partial products before mutation.']
    observed=sorted({tuple(t[1]) for t in compensation if isinstance(t[1],tuple)})
    for c,p in observed: lines.append(f'        observed_{c}_{p} = all_columns[{c}][{p}]')
    lines.append('        # Apply every original slot deletion in reverse position order.')
    for c,p in sorted(deletions,reverse=True):lines.append(f'        all_columns[{c}].pop({p})')
    lines.append('        # Boolean observation compensation at genuine weighted slots.')
    for col, feature in compensation:
        if feature=='ONE': expr='one'
        elif isinstance(feature,tuple):expr=f'observed_{feature[0]}_{feature[1]}'
        elif feature[0]=='~':expr=f'self._not({feature[1]})'
        else:expr=feature
        lines.append(f'        all_columns[{col}].append({expr})')
    return parent.replace(anchor,'\n'.join(lines)+'\n'+anchor)

def read_node_bits(circuit, ids, indices):
    output={node:np.zeros(len(indices),dtype=np.int64) for node in ids}
    for begin in range(0,len(indices),64):
        if time.monotonic()>deadline:return output
        chunk=S[indices[begin:begin+64]].tolist(); values=_simulate_packed_values(circuit,chunk,input_width=9)
        for node in ids:
            word=values[node]
            output[node][begin:begin+len(chunk)]=[(word>>i)&1 for i in range(len(chunk))]
    return output

def main():
    if time.monotonic()+80>deadline:return
    idx=np.arange(0,len(S),256,dtype=np.int64)
    reference=(S[idx,0].astype(np.int64)*S[idx,1]+S[idx,2].astype(np.int64)*S[idx,3]).astype(float)
    circuit=base.load(HERE/'trial_039/candidate.py')
    raw=np.asarray(circuit.simulate_many(S[idx].tolist()),dtype=np.int64)
    rounded=lambda x:np.floor(x/128.+.5)
    base_err=(reference/128.-rounded(raw))
    features={}
    # Explicit candidate observation vector of original semantic node IDs.
    entries=[(c,p,x['node']) for c,col in enumerate(original) for p,x in enumerate(col)
             if c<=10 and x['node'] not in (0,1) and (c,p) not in base_del]
    ids=sorted({node for c,p,node in entries}); vals=read_node_bits(frozen,ids,idx)
    for c,p,node in entries:features[(c,p)]=vals[node]
    for bus,name in enumerate('abcd'):
        for bit in range(9):features[f'{name}[{bit}]']=(S[idx,bus].astype(np.int64)>>bit)&1
    actions=[]
    original_comp=((5,'ONE'),(3,'ONE'))
    # Coordinate descent over round-boundary crossings with true residual
    # errors; rank additions and substitutions without treating absent samples
    # as don't cares. Offline proxy never decides eligibility.
    for col in (3,4,5,6,7):
        for term,v in features.items():
            if isinstance(term,str): continue
            for prior in (original_comp, ((5,'ONE'),), ((3,'ONE'),), ()):
                proposed=prior+((col,term),)
                delta=(rounded(raw+(1<<col)*v)-rounded(raw))
                # Removing a constant contributes negative weighted offset.
                removed_const=sum((1<<c) for c,t in original_comp if (c,t) not in prior)
                approx=rounded(raw-removed_const+(1<<col)*v)
                err=reference/128.-approx
                rmse=float(np.sqrt(np.mean(err*err)))
                fanin=0 if isinstance(term,str) else 1
                score=rmse+fanin*.003+len(proposed)*.001
                actions.append((score,rmse,col,term,prior))
    actions.sort(key=lambda x:x[0])
    seen=set()
    for score,rmse,col,term,prior in actions:
        if len(records)>=80 or time.monotonic()+35>deadline:break
        proposal=prior+((col,term),)
        key=repr(proposal)
        if key in seen:continue
        seen.add(key)
        tag=f'trial_{len(records):03d}'; directory=HERE/tag;directory.mkdir(exist_ok=True)
        path=directory/'candidate.py';path.write_text(source(base_del,proposal))
        record={'name':tag,'seed':seed,'deletions':base_del,'compensation':[
            {'column':c,'predicate':str(t)} for c,t in proposal],
            'proxy_rmse':rmse,'proxy_score':score,'budget_seconds':1800,
            'observations':[str(term)]}
        try:
            circ=base.load(path)
            if time.monotonic()+12>deadline:break
            record['screen']=base.metrics(circ,idx)
            if (record['screen']['evm_db'] < -57.20 and time.monotonic()+12<deadline):
                record['validation']=base.metrics(circ,np.arange(0,len(S),32,dtype=np.int64))
        except Exception as e:record['error']=repr(e)
        records.append(record);base.save();print(json.dumps(record),flush=True)
    print('finished',len(records),'remaining',deadline-time.monotonic(),flush=True)

if __name__=='__main__':main()
