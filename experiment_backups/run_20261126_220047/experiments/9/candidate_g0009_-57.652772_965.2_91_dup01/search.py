"""Deterministic wide deletion/compensation search on the fixed external stimulus.

Proxy models weighted slots and rounded output boundaries; real candidate simulation,
weighted gate cost and eventual complete evaluator remain authoritative.
"""
import importlib.util
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent
WORK = ROOT.parents[2]
CLOCK = ROOT / 'deadline.json'
if CLOCK.exists():
    clock = json.loads(CLOCK.read_text())
else:
    start = time.monotonic()
    clock = {'start': start, 'deadline': start + 30 * 60, 'seed': 908, 'max_trials': 80}
    CLOCK.write_text(json.dumps(clock, indent=2) + '\n')

def remaining():
    return clock['deadline'] - time.monotonic()

def module(path):
    spec = importlib.util.spec_from_file_location('wide_parent', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def main():
    import sys
    sys.path.insert(0, str(Path('/home/guoliang/open_question_solver')))
    parent = module(ROOT / 'parent.py')
    archive = json.loads((WORK / 'generations/pareto_archive/archive.json').read_text())['records']
    pop = [r['objectives'] for r in archive]
    samples = np.load(WORK / 'stimulus.npy', allow_pickle=False)
    n = len(samples)
    rng = np.random.default_rng(clock['seed'])
    screening = np.sort(rng.choice(n, size=min(4096, n), replace=False))
    validation = np.sort(rng.choice(n, size=min(32768, n), replace=False))
    sb = samples[screening]
    vb = samples[validation]
    class Inspect(parent.Candidate):
        def _product_columns(self, a,b,c,d,zero,one):
            cols = super()._product_columns(a,b,c,d,zero,one)
            self.original = [row[:] for row in cols]
            return cols
    base = Inspect()._build_circuit()
    slots = [(col,pos,node) for col,row in enumerate(base.original) for pos,node in enumerate(row) if col <= 10 and node not in (base._zero,base._one)]
    inputs = sb.tolist()
    base_raw = np.asarray(base.simulate_many(inputs),dtype=np.int64)
    target = (sb[:,0]*sb[:,1]+sb[:,2]*sb[:,3]).astype(np.float64)/128
    denom = np.linalg.norm(target)
    bitcache = {}
    # Evaluate only the original pre-compression DAG once on the fixed subset.
    bits = np.zeros((len(base.nodes),len(sb)),dtype=np.uint8)
    for i,node in enumerate(base.nodes):
        k=node.kind
        if k == 'ZERO': continue
        if k == 'ONE': bits[i]=1; continue
        if k.startswith('IN_'):
            bus='ABCD'.index(k[-1]); ix=base.input_ids.index(i)-9*bus
            bits[i]=(sb[:,bus]>>ix)&1
            continue
        args=[bits[x] for x in node.inputs]
        if k=='AND': bits[i]=args[0]&args[1]
        elif k=='OR': bits[i]=args[0]|args[1]
        elif k=='XOR': bits[i]=args[0]^args[1]
        elif k=='NOT': bits[i]=1-args[0]
        elif k=='MUX_XOR': bits[i]=args[4]^((args[0]&args[1])|(args[2]&args[3]))
        else: raise RuntimeError(k)
    def evm(raw, ref=target, norm=denom):
        return float(20*np.log10(np.linalg.norm(ref-np.floor(raw/128+0.5))/norm))
    def dominates(p,q): return all(x<=y+1e-8 for x,y in zip(p,q))
    record = {'clock':clock,'workload':str(WORK/'stimulus.npy'),'parent':{'objectives':[965.2,-57.65277192275167,91]},'original_columns':[[int(x) for x in row] for row in base.original], 'slots':slots,'trials':[],'screening_size':len(sb),'validation_size':len(vb),'population':pop}
    manifest = ROOT/'manifest.json'
    manifest.write_text(json.dumps(record,indent=2)+'\n')
    # Candidate selection: low-weight slot energy, empirical bias, same-node sharing.
    arr=np.array([bits[node].astype(np.int32)*(1<<col) for col,pos,node in slots],dtype=np.int32)
    idx=list(range(len(slots)))
    cheap=sorted(idx,key=lambda i:(np.mean(arr[i]**2)**.5+abs(np.mean(arr[i]))*.2)/(1+sum(slots[j][2]==slots[i][2] for j in idx)))
    sequences=[]
    for seq in (cheap,sorted(idx,key=lambda i:(slots[i][0],slots[i][1])),sorted(idx,key=lambda i:(slots[i][0],-slots[i][1]))):
        for sz in (1,2,3,4,6,8,12,16,20,24): sequences.append(tuple(sorted(seq[:sz])))
    for col in range(4,11):
        ids=[i for i,s in enumerate(slots) if s[0]==col]
        for size in (2,4,8): sequences.append(tuple(sorted(ids[:size])))
    for _ in range(32):
        if remaining()<70: break
        size=random.Random(clock['seed']+_).choice((2,3,4,6,8,12,16,20,24))
        pool=cheap[:min(len(cheap),size*5+15)]
        sequences.append(tuple(sorted(random.Random(clock['seed']+_+2000).sample(pool,min(size,len(pool))))))
    sequences=list(dict.fromkeys(s for s in sequences if s))
    # Retained partial-product semantic observations only; no full-circuit rewrite.
    trials=0
    best=None
    for chosen in sequences:
        if remaining()<75 or trials>=clock['max_trials']: break
        removed=[slots[i] for i in chosen]
        retained=[s for i,s in enumerate(slots) if i not in chosen]
        lost=arr[list(chosen)].sum(axis=0)
        original_guess=base_raw-lost
        observations=[]
        # Rank single-bit and AND/OR shared predictors using signed residual and boundary crossings.
        seen=set()
        for col,pos,node in retained:
            if node not in seen and col<=10:
                seen.add(node); observations.append((node,bits[node].astype(np.int32),str(node),0))
        for node in base.input_ids:
            if node not in seen: observations.append((node,bits[node].astype(np.int32),str(node),0))
        candidates=[]
        for node,mask,expr,extra in observations:
            for col in range(4,11):
                shift=1<<col
                proxy=evm(original_guess+shift*mask)
                candidates.append((proxy+0.001*extra,col,('node',node),mask,expr))
        for col in range(4,11):
            candidates.append((evm(original_guess+(1<<col))+0.004,col,('one',),np.ones(len(sb),dtype=np.int32),'one'))
        candidates.sort(key=lambda x:x[0])
        # Approximate compressor behavior is not additive; use proxy only for prioritization.
        proposed=[[]]
        for entry in candidates[:3]: proposed.append([entry])
        if len(chosen)>=3:
            first=candidates[0]
            residual=original_guess+(1<<first[1])*first[3]
            second=sorted(candidates,key=lambda x:evm(residual+(1<<x[1])*x[3])+0.0005*int(x[2]!=first[2]))[0]
            proposed.append([first,second])
        best_proxy=min(proposed,key=lambda acts:evm(original_guess+sum((1<<x[1])*x[3] for x in acts))+.001*len(acts))
        comp=[(x[1],x[2]) for x in best_proxy]
        proxy=evm(original_guess+sum((1<<x[1])*x[3] for x in best_proxy))
        # Keep large diverse deletion groups, even if crude additive proxy dislikes them.
        class Trial(parent.Candidate):
            def _product_columns(self,a,b,c,d,zero,one):
                columns=super()._product_columns(a,b,c,d,zero,one)
                for col,pos,node in sorted(removed,key=lambda x:(x[0],x[1]),reverse=True):
                    assert columns[col][pos]==node
                    del columns[col][pos]
                for col,action in comp:
                    columns[col].append(one if action[0]=='one' else action[1])
                return columns
        trial=Trial()._build_circuit()
        gate=float(trial.gatecost().total)
        count=int(trial.partial_product_count)
        sr=np.asarray(trial.simulate_many(inputs),dtype=np.int64)
        se=evm(sr)
        trials+=1
        item={'number':trials,'deleted':[(c,p) for c,p,node in removed], 'deleted_node_ids':[node for c,p,node in removed], 'compensation':comp,'observations':[str(x[1]) for x in comp if x[1][0]=='node'], 'seed':clock['seed'],'proxy_evm':proxy,'screen_evm':se,'gate_cost':gate,'partial_product_count':count,'seconds_remaining':remaining()}
        record['trials'].append(item)
        if se < -57.49 and (best is None or gate < best['gate_cost']+20 or count < best['partial_product_count']):
            ve=evm(np.asarray(trial.simulate_many(vb.tolist()),dtype=np.int64), (vb[:,0]*vb[:,1]+vb[:,2]*vb[:,3]).astype(float)/128, np.linalg.norm((vb[:,0]*vb[:,1]+vb[:,2]*vb[:,3]).astype(float)/128))
            item['validation_evm']=ve
            if ve< -57.57 and not any(dominates(p,(gate,ve,count)) for p in pop if p[0] <=gate and p[2]<=count and p[1]<ve-.15):
                if best is None or (count,gate,ve)<(best['partial_product_count'],best['gate_cost'],best['validation_evm']):
                    best=item
                    record['best_screened']=item
        manifest.write_text(json.dumps(record,indent=2)+'\n')
        print(json.dumps({k:item[k] for k in ('number','deleted','compensation','proxy_evm','screen_evm','gate_cost','partial_product_count') }),flush=True)
    record['search_finished']=time.monotonic()
    record['remaining']=remaining()
    manifest.write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps({'trials':trials,'remaining':remaining(),'best':best}),flush=True)

if __name__ == '__main__':
    main()
