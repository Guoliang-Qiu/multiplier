"""Deterministic deadline-bound wide partial-product search on fixed stimulus."""
import importlib.util
import json
import pathlib
import random
import sys
import time
import numpy as np

ROOT=pathlib.Path('/home/guoliang/multiplier')
DIR=ROOT/'experiments/14/candidate_g0014_0006'
TIMING=json.loads((DIR/'timing.json').read_text())
START,DEADLINE,SEED=TIMING['start'],TIMING['deadline'],TIMING['seed']
RNG=random.Random(SEED)
PARENT=DIR/'parent.py'
SOURCE=PARENT.read_text()
START_METHOD=SOURCE.index('    def _product_columns(self, a, b, c, d, zero, one):')
END_METHOD=SOURCE.index('\ndef build_circuit():',START_METHOD)
spec=importlib.util.spec_from_file_location('frozen_parent',PARENT)
module=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=module
spec.loader.exec_module(module)
Candidate=module.Candidate
samples=np.load(ROOT/'stimulus.npy',mmap_mode='r')
screen_idx=np.arange(0,len(samples),128,dtype=int)
valid_idx=np.arange(0,len(samples),16,dtype=int)
reference=(samples[screen_idx,0].astype(np.int64)*samples[screen_idx,1]+samples[screen_idx,2].astype(np.int64)*samples[screen_idx,3]).astype(np.float64)
reference_val=(samples[valid_idx,0].astype(np.int64)*samples[valid_idx,1]+samples[valid_idx,2].astype(np.int64)*samples[valid_idx,3]).astype(np.float64)

def live(reserve=0):
    return time.monotonic()+reserve<DEADLINE

def values_for(circuit,rows):
    """Vectorized semantic node evaluation; these estimates never certify EVM."""
    values=[None]*len(circuit.nodes)
    n=len(rows)
    values[circuit._zero]=np.zeros(n,dtype=np.uint8)
    values[circuit._one]=np.ones(n,dtype=np.uint8)
    for bus in range(4):
        for bit in range(9):
            values[circuit.input_ids[bus*9+bit]]=((rows[:,bus]>>bit)&1).astype(np.uint8)
    for i,node in enumerate(circuit.nodes):
        if values[i] is not None:continue
        k=node.kind
        if k=='NOT':values[i]=1-values[node.inputs[0]]
        elif k=='AND':values[i]=values[node.inputs[0]]&values[node.inputs[1]]
        elif k=='OR':values[i]=values[node.inputs[0]]|values[node.inputs[1]]
        elif k=='XOR':values[i]=values[node.inputs[0]]^values[node.inputs[1]]
        elif k=='MUX_XOR':
            a,b,c,d,e=(values[x] for x in node.inputs)
            values[i]=e^((a&b)|(c&d))
        else:raise ValueError((i,k))
    return values

def raw_for(circuit,rows):
    values=values_for(circuit,rows)
    raw=np.zeros(len(rows),dtype=np.int64)
    for bit,i in enumerate(circuit.output_ids):raw+=values[i].astype(np.int64)<<bit
    return raw-((raw>>18)&1)*524288

def error(raw,exact):
    return float(np.mean((exact/128-np.floor(raw/128+0.5))**2))

layout=Candidate()
a,b,c,d,z,o=layout.setup()
original=layout._product_columns_before_compensation(a,b,c,d,z,o)
slots=[(col,pos) for col in range(4,11) for pos in range(len(original[col]))]
slot_nodes={s:original[s[0]][s[1]] for s in slots}
parent=Candidate()._build_circuit()
base_raw=raw_for(parent,samples[screen_idx])
semantic=values_for(layout,samples[screen_idx])
slot_signal={s:semantic[n].astype(np.int64)*(1<<s[0]) for s,n in slot_nodes.items()}
base_deletes=((4,1),(4,4),(10,10))
base_comps=((5,'one',None),(10,'one',None))
node_repeats={n:sum(n==x for x in slot_nodes.values()) for n in set(slot_nodes.values())}
info={f'{col}:{pos}':{'node':n,'kind':layout.nodes[n].kind,'ones_fraction':float(semantic[n].mean()),'weighted_mean':float(slot_signal[(col,pos)].mean()),'weighted_std':float(slot_signal[(col,pos)].std()),'repetitions':node_repeats[n]} for (col,pos),n in slot_nodes.items()}
(DIR/'original_slots.json').write_text(json.dumps({'columns':[{'column':col,'nodes':xs,'count':len(xs)} for col,xs in enumerate(original)],'total_precompression_slots':sum(map(len,original)),'mutable_slots':info},indent=2)+'\n')
residual=reference/128-np.floor(base_raw/128+0.5)
parent_mse=float(np.mean(residual**2))
available=[s for s in slots if s not in base_deletes and slot_nodes[s]!=z]
features=[]
for s in available:
    if slot_nodes[s] not in (z,o):features.append(('slot',s,semantic[slot_nodes[s]].astype(np.int64)))
for i,n in enumerate(layout.input_ids):features.append(('input',i,semantic[n].astype(np.int64)))
features=features[:110]

def actions_for(deleted,max_bits=8):
    """Greedy rounded-error coordinate decisions on shared retained observation bits."""
    removed=sum((slot_signal[s] for s in deleted if s not in base_deletes),np.zeros(len(reference),dtype=np.int64))
    adjusted=base_raw-removed
    actions=list(base_comps)
    bank=[('one',None,np.ones(len(reference),dtype=np.int64))]
    for kind,key,arr in features:
        if kind!='slot' or key not in deleted:bank.append((kind,key,arr))
    small=[x for x in bank[1:] if x[0]=='input' and x[1] in (0,1,2,3,9,10,11,18,19,27,28)]
    for j in range(len(small)):
        for k in range(j+1,len(small)):
            if len(bank)>165:break
            u,v=small[j],small[k]
            for op,arr in (('and',u[2]&v[2]),('or',u[2]|v[2]),('xor',u[2]^v[2])):bank.append((op,(u[1],v[1]),arr))
    current=error(adjusted,reference)
    for iteration in range(max_bits-len(actions)):
        if not live(10):break
        best=None
        for col in range(4,11):
            shift=1<<col
            for kind,key,arr in bank:
                for inverse in (False,True) if kind in ('input','slot') else (False,):
                    new_raw=adjusted+shift*(1-arr if inverse else arr)
                    mse=error(new_raw,reference)
                    penalty=0.0000015 if kind=='one' else 0.000004 if kind in ('slot','input') else 0.000013
                    score=mse+penalty*(len(actions)+1)
                    if best is None or score<best[0]:best=(score,mse,col,kind,key,inverse,new_raw)
        if best is None or best[1]>=current-0.0000003:break
        _,current,col,kind,key,inverse,adjusted=best
        actions.append((col,('not_' if inverse else '')+kind,key))
    return actions,current

def source_for(deleted,actions):
    lines=['    def _product_columns(self, a, b, c, d, zero, one):','        """Delete original weighted positions; append explicit local correction bits."""','        columns = self._product_columns_before_compensation(a, b, c, d, zero, one)','        original = [bucket[:] for bucket in columns]']
    for col,pos in sorted(deleted,reverse=True):lines.append(f'        del columns[{col}][{pos}]')
    for col,kind,key in actions:
        if kind=='one':expr='one'
        elif kind in ('slot','not_slot'):
            expr=f'original[{key[0]}][{key[1]}]'
            if kind.startswith('not_'):expr=f'self._not({expr})'
        elif kind in ('input','not_input'):
            expr='(a + b + c + d)['+str(key)+']'
            if kind.startswith('not_'):expr=f'self._not({expr})'
        else:
            u,v=key
            expr=f'self._{kind}((a + b + c + d)[{u}], (a + b + c + d)[{v}])'
        lines.append(f'        columns[{col}].append({expr})')
    lines.append('        return columns')
    return SOURCE[:START_METHOD]+'\n'.join(lines)+'\n'+SOURCE[END_METHOD:]

def load_trial(path,serial):
    spec=importlib.util.spec_from_file_location('trial_'+str(serial),path)
    mod=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=mod
    spec.loader.exec_module(mod)
    return mod.build_circuit()

ranking=[]
for s in available:
    proxy=error(base_raw-slot_signal[s],reference)
    ranking.append((proxy-parent_mse-0.000007/(node_repeats[slot_nodes[s]]+0.5),s))
ranking.sort()
priorities=[s for _,s in ranking]
sets=[]
def add(seq):
    seq=tuple(sorted(set(base_deletes)|set(seq)))
    if len(seq)<=24 and seq not in sets:sets.append(seq)
add(())
for length in (1,2,3,4,6,8,10,12,16,20,24):
    add(priorities[:max(0,length-3)])
    add([s for s in available if s[0]<=(4+length//5)][:max(0,length-3)])
    add(sorted(available,key=lambda s:(s[0],s[1]))[max(0,length//4):max(0,length//4)+max(0,length-3)])
    add(sorted(available,key=lambda s:(node_repeats[slot_nodes[s]],s[0]))[:max(0,length-3)])
for restart in range(22):
    if not live(12):break
    pool=priorities[:min(len(priorities),20+restart*2)]
    selected=RNG.sample(pool,min(len(pool),RNG.choice((3,5,7,10,13,17,21))))
    add(selected)
    add(selected[:max(0,len(selected)-RNG.randint(2,5))])
manifest={'seed':SEED,'start':START,'deadline':DEADLINE,'parent':{'gate_cost':parent.gatecost().total,'partial_product_count':parent.partial_product_count,'screen_mse':parent_mse,'deletions':base_deletes,'compensation':base_comps},'trials':[],'shortlist':[]}
scored=[]
for deleted in sets:
    if not live(12):break
    removed=sum((slot_signal[s] for s in deleted if s not in base_deletes),np.zeros(len(reference),dtype=np.int64))
    proxy=error(base_raw-removed,reference)-0.000002*len(deleted)+0.0000001*len({slot_nodes[s] for s in deleted})
    scored.append((proxy,deleted))
scored.sort()
beam=[]
for width in (3,4,5,6,7,8,9,10,12,14,16,18,20,22,24):beam.extend(sorted(x for x in scored if abs(len(x[1])-width)<=1)[:4])
beam.extend(scored[:15])
seen=set()
for proxy,deleted in beam:
    if deleted in seen:continue
    seen.add(deleted)
    if len(manifest['trials'])>=80 or not live(25):break
    actions,predicted_mse=actions_for(deleted)
    if not live(15):break
    number=len(manifest['trials'])
    trial_dir=DIR/'trials'/f'{number:03d}'
    trial_dir.mkdir(parents=True,exist_ok=True)
    path=trial_dir/'candidate.py'
    path.write_text(source_for(deleted,actions))
    record={'number':number,'source':str(path),'deletions':deleted,'observations':[x for x in actions if x[1]!='one'],'compensation':actions,'proxy_score':proxy,'proxy_mse':predicted_mse,'seed':SEED}
    try:
        circuit=load_trial(path,number)
        record['gate_cost']=circuit.gatecost().total
        record['partial_product_count']=circuit.partial_product_count
        record['screen_mse']=error(raw_for(circuit,samples[screen_idx]),reference)
        if record['screen_mse']<parent_mse*1.025 and live(12):record['validation_mse']=error(raw_for(circuit,samples[valid_idx]),reference_val)
    except Exception as exc:record['failure']=repr(exc)
    manifest['trials'].append(record)
    (trial_dir/'metrics.json').write_text(json.dumps(record,indent=2)+'\n')
    (DIR/'search_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({k:record.get(k) for k in ('number','gate_cost','partial_product_count','screen_mse','validation_mse','failure')}),flush=True)
valid=[r for r in manifest['trials'] if 'validation_mse' in r]
valid.sort(key=lambda r:(r['validation_mse'],r['gate_cost'],r['partial_product_count']))
manifest['shortlist']=[r['number'] for r in valid[:6]]
manifest['search_finished_monotonic']=time.monotonic()
(DIR/'search_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print('shortlist',manifest['shortlist'],'remaining',DEADLINE-time.monotonic(),flush=True)
