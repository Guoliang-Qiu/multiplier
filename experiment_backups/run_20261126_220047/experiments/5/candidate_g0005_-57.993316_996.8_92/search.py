"""Deterministic wide deletion search using fixed-workload vectorized proxy."""
import importlib.util
import json
from pathlib import Path
import random
import time
import numpy as np

start = time.monotonic()
deadline = start + 30 * 60
ROOT = Path('/home/guoliang/multiplier')
DIR = ROOT / 'experiments/5/candidate_g0005_0007'
PARENT = DIR / 'parent.py'
SEED = 19073
rng = random.Random(SEED)
spec = importlib.util.spec_from_file_location('frozen_parent', PARENT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
parent_source = PARENT.read_text()
assert parent_source == (ROOT / 'generations/5/candidate_g0005_0007.py').read_text()
class Capture(module.Candidate):
    def _product_columns(self,*args):
        columns=super()._product_columns(*args)
        self.original=[list(col) for col in columns]
        return columns
parent=Capture()._build_circuit()
original=parent.original
slots=[(c,p) for c in range(4,11) for p,n in enumerate(original[c]) if n not in (parent._zero,parent._one)]
work=np.load(ROOT/'stimulus.npy',mmap_mode='r')
indices=np.linspace(0,len(work)-1,8192,dtype=np.int64)
samples=work[indices].astype(np.int64)
inputs=[tuple(map(int,row)) for row in samples]
raw0=np.asarray(parent.simulate_many(inputs),dtype=np.int64)
ref=(samples[:,0]*samples[:,1]+samples[:,2]*samples[:,3]).astype(np.float64)/128
ref_norm=np.mean(ref*ref)
values=[None]*len(parent.nodes)
for bus in range(4):
    for bit in range(9):
        values[parent.input_ids[bus*9+bit]]=((samples[:,bus]>>bit)&1).astype(np.int8)
for i,node in enumerate(parent.nodes):
    if values[i] is not None: continue
    k=node.kind
    if k=='ZERO': v=np.zeros(len(samples),dtype=np.int8)
    elif k=='ONE': v=np.ones(len(samples),dtype=np.int8)
    elif k=='NOT': v=1-values[node.inputs[0]]
    elif k=='AND': v=values[node.inputs[0]]&values[node.inputs[1]]
    elif k=='OR': v=values[node.inputs[0]]|values[node.inputs[1]]
    elif k=='XOR': v=values[node.inputs[0]]^values[node.inputs[1]]
    elif k=='MUX_XOR':
        a,b,c,d,e=(values[j] for j in node.inputs)
        v=e^((a&b)|(c&d))
    else: raise ValueError(k)
    values[i]=v
vectors={s:values[original[s[0]][s[1]]].astype(np.int32) for s in slots}
features=[]
for col in range(4,11):
    for pos,node in enumerate(original[col]):
        if node not in (parent._zero,parent._one):
            features.append((f'columns[{col}][{pos}]',values[node],(col,pos)))
for bus,name in enumerate('abcd'):
    for bit in range(7):
        features.append((f'{name}[{bit}]',values[parent.input_ids[9*bus+bit]],None))
cut=parent_source.index('    def _product_columns(self, a, b, c, d, zero, one):')
end=parent_source.index('\ndef build_circuit():',cut)
def source_for(deleted,additions):
    lines=['    def _product_columns(self, a, b, c, d, zero, one):',
           '        """Preserve parent layout, then delete original indexed slots.',
           '        Corrections are explicit pre-compression weighted column bits.',
           '        """']
    parent_body=parent_source[cut:end].splitlines()
    lines.extend(parent_body[2:-1])
    for j,(col,expr) in enumerate(additions):
        lines.append(f'        correction_{j} = {expr}')
    for col,pos in sorted(deleted,reverse=True):
        lines.append(f'        del columns[{col}][{pos}]')
    for j,(col,expr) in enumerate(additions):
        lines.append(f'        columns[{col}].append(correction_{j})')
    lines.append('        return columns')
    return parent_source[:cut]+'\n'.join(lines)+'\n'+parent_source[end:]
def proxy(delta):
    err=ref-np.floor((raw0+delta)/128+0.5)
    return float(np.mean(err*err))
base=proxy(0)
rank=sorted((proxy(-(1<<s[0])*vectors[s])-base,s) for s in slots)
def compensate(deleted,limit):
    removed=set(deleted)
    delta=-sum(((1<<s[0])*vectors[s] for s in deleted),np.zeros(len(samples),dtype=np.int32))
    available=[(e,v) for e,v,s in features if s not in removed]
    actions=[('one',np.ones(len(samples),dtype=np.int32),0)]
    for expr,v in available:
        actions.extend([(expr,v.astype(np.int32),0),(f'self._not({expr})',(1-v).astype(np.int32),0)])
    if len(deleted)>1:
        top=sorted(available,key=lambda t:abs(np.mean(delta*t[1])),reverse=True)[:7]
        for i,(e,v) in enumerate(top):
            for f,w in top[i+1:]:
                actions.extend([(f'self._and({e}, {f})',(v&w).astype(np.int32),2),
                                (f'self._or({e}, {f})',(v|w).astype(np.int32),2),
                                (f'self._xor({e}, {f})',(v^w).astype(np.int32),4)])
    used=[]; current=proxy(delta)
    for step in range(limit):
        if time.monotonic()>=deadline: break
        best=(current,None,None)
        for col in range(4,11):
            for expr,v,complexity in actions:
                loss=proxy(delta+(1<<col)*v)+0.000001*(complexity+1+step)
                if loss<best[0]-1e-10: best=(loss,(col,expr),(1<<col)*v)
        if best[1] is None: break
        used.append(best[1]);delta+=best[2];current=proxy(delta)
    # Do not accept a compensation whose gate cost exceeds frozen parent;
    # complete weighted cost is measured after construction in each trial.
    return current,used
manifest={'seed':SEED,'budget_seconds':1800,'start_monotonic':start,
          'workload':str(ROOT/'stimulus.npy'),'parent':{'cost':996.8,'evm_db':-57.99331559074916,'slots':92},
          'original_columns':{str(c):[(p,int(n),parent.nodes[n].kind) for p,n in enumerate(original[c])] for c in range(11)},
          'baseline_proxy_mse':base,'ranked_single_deletions':[(float(v),list(s)) for v,s in rank], 'trials':[]}
def save(): (DIR/'search_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
save()
seen=set();best=None;tested=0
for width in (1,2,3,4,5,6,8,10,12,16,20,24):
    if time.monotonic()>=deadline or tested>=80: break
    pool=[s for _,s in rank[:min(len(rank),max(12,width*3))]]
    proposed=([(s,) for s in slots[:8]] if width==1 else [tuple(s for _,s in rank[:width])])
    for col in (4,5,6,7,8):
        group=[s for s in pool if s[0] in (col,col+1)]
        if len(group)>=width: proposed.append(tuple(group[:width]))
    for restart in range(5):
        if time.monotonic()>=deadline: break
        shuffled=list(pool);rng.shuffle(shuffled);proposed.append(tuple(shuffled[:width]))
    for group in proposed:
        if time.monotonic()>=deadline or tested>=80: break
        deleted=tuple(sorted(set(group)))
        if len(deleted)!=width or deleted in seen:continue
        seen.add(deleted)
        # Backward deletion removes a redundant member when rounded proxy improves.
        while len(deleted)>1 and width<=3 and time.monotonic()<deadline:
            delta=-sum(((1<<s[0])*vectors[s] for s in deleted),np.zeros(len(samples),dtype=np.int32))
            mse,s=min((proxy(delta+(1<<s[0])*vectors[s]),s) for s in deleted)
            if mse>=proxy(delta)-1e-8:break
            deleted=tuple(x for x in deleted if x!=s)
        if deleted in seen and deleted!=tuple(sorted(set(group))):continue
        seen.add(deleted)
        estimated,additions=compensate(deleted,min(8,max(1,width//2+1)))
        if time.monotonic()+15>=deadline:break
        trialdir=DIR/'trials'/f'{tested:03d}';trialdir.mkdir(parents=True,exist_ok=True)
        source=trialdir/'candidate.py';source.write_text(source_for(deleted,additions))
        tested+=1
        try:
            s=importlib.util.spec_from_file_location(f'trial_{tested}',source)
            m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
            circuit=m.build_circuit();cost=circuit.gatecost().total
            raw=np.asarray(circuit.simulate_many(inputs),dtype=np.int64)
            actual=float(np.mean((ref-np.floor(raw/128+0.5))**2))
            evm=float(10*np.log10(actual/ref_norm))
            metrics={'width':len(deleted),'deleted':[list(x) for x in deleted],
                     'compensation':[{'column':c,'observation':e} for c,e in additions],
                     'proxy_mse':estimated,'screen_mse':actual,'screen_evm_db':evm,
                     'gate_cost':cost,'partial_product_count':circuit.partial_product_count,'source':str(source)}
            (trialdir/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
            manifest['trials'].append(metrics)
            if evm < -57.65 and (best is None or
                cost+max(0,evm+57.99)*65+len(deleted)*0.2 <
                best['gate_cost']+max(0,best['screen_evm_db']+57.99)*65+best['width']*0.2):best=metrics
        except Exception as exc:manifest['trials'].append({'source':str(source),'error':repr(exc)})
        save()
    print('width',width,'trials',tested,'best',None if best is None else (best['gate_cost'],best['screen_evm_db'],best['width']),flush=True)
manifest['search_seconds']=time.monotonic()-start
manifest['selected_screen']=best
save()
print('SEARCH DONE',manifest['search_seconds'],'best',best,flush=True)
