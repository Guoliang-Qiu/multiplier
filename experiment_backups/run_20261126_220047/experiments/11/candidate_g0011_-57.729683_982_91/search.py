"""Synchronous deterministic wide deletion and local compensation search.

Persistent start/deadline are initialized before any trial and never reset.
Only externally configured stimulus.npy is sampled for screening.
"""
import importlib.util
import json
from pathlib import Path
import random
import sys
import time
import numpy as np

ROOT=Path('/home/guoliang/multiplier')
EXP=ROOT/'experiments/11/candidate_g0011_0001'
B=EXP/'budget.json'
if B.exists(): budget=json.loads(B.read_text())
else:
    start=time.monotonic()
    budget={'start_monotonic':start,'deadline_monotonic':start+1800,'seed':110001,'maximum_trials':80}
    B.write_text(json.dumps(budget,indent=2)+'\n')
deadline=budget['deadline_monotonic']
def remaining(): return deadline-time.monotonic()
if remaining()<=0: raise SystemExit('Search deadline already expired; finalization only')
sys.path.insert(0,'/home/guoliang/open_question_solver')
from tools.circuit_kit.circuit.simulation import _simulate_packed_values
rng=random.Random(budget['seed'])
parent_file=EXP/'parent.py'
spec=importlib.util.spec_from_file_location('frozen_parent_wide',parent_file)
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
text=parent_file.read_text()
start_method=text.index('    def _product_columns(self, a, b, c, d, zero, one):')
head=text[:start_method]
footer='\ndef build_circuit():\n    return Candidate()._build_circuit()\n'
# Generate parent's entire original columns, rather than guessed row indices.
source=mod.Candidate()
a,b,c,d,zero,one=source.setup()
cols=source._product_columns(a,b,c,d,zero,one)
original=[(col,pos,node) for col in range(11) for pos,node in enumerate(cols[col])]
slots={(col,pos):node for col,pos,node in original}
work=np.load(ROOT/'stimulus.npy',mmap_mode='r',allow_pickle=False)
small=work[np.linspace(0,len(work)-1,3072,dtype=int)]
medium=work[np.linspace(7,len(work)-1,16384,dtype=int)]

def vectors(circuit,samples,ids):
    result={node:np.empty(len(samples),dtype=np.int8) for node in ids}
    for start in range(0,len(samples),64):
        if remaining()<50: raise TimeoutError('Deadline reached')
        chunk=samples[start:start+64].tolist()
        values=_simulate_packed_values(circuit,chunk,input_width=9)
        for node in ids:
            result[node][start:start+len(chunk)]=np.fromiter(((values[node]>>j)&1 for j in range(len(chunk))),dtype=np.int8,count=len(chunk))
    return result
ids=set(slots.values())|set(source.input_ids)|{zero,one}
vec=vectors(source,small,ids)
parent=mod.build_circuit()
base=np.asarray(parent.simulate_many(small.tolist()),dtype=np.int32)
ref=(small[:,0].astype(float)*small[:,1]+small[:,2].astype(float)*small[:,3])/128
norm=float(np.linalg.norm(ref))
# Cone fanout yields an intentionally rough reachability proxy; complete
# weighted cost is recomputed for every instantiated trial.
fan=[0]*len(source.nodes)
for node in source.nodes:
    for arg in node.inputs:fan[arg]+=1
savings={}
for pair,node in slots.items():
    seen=set(); stack=[node];total=0.
    while stack:
        v=stack.pop()
        if v in seen or fan[v]>2:continue
        seen.add(v);n=source.nodes[v]
        total+={'AND':1,'OR':1,'XOR':3,'MUX_XOR':4.8}.get(n.kind,0)
        stack.extend(n.inputs)
    savings[pair]=total
manifest_file=EXP/'manifest.json'
manifest={'budget':budget,'parent':{'cost':parent.gatecost().total,'slots':parent.partial_product_count,'evm_db':-57.72968266051895},
          'original_columns':{str(col):[{'position':pos,'node':node,'kind':source.nodes[node].kind} for cc,pos,node in original if cc==col] for col in range(11)},
          'trials':[],'finalists':[]}
if manifest_file.exists():
    previous=json.loads(manifest_file.read_text());manifest['trials']=previous['trials'];manifest['finalists']=previous['finalists']
def persist(): manifest_file.write_text(json.dumps(manifest,indent=2)+'\n')
persist()

def predict(pairs):
    delta=np.zeros(len(small),dtype=np.int32)
    for col,pos in pairs:delta+=vec[slots[(col,pos)]].astype(np.int32)*(1<<col)
    rounded=np.floor((base-delta)/128+.5)
    mse=float(np.mean((ref-rounded)**2))
    bias=float(np.mean(ref-rounded))
    crossings=float(np.mean(rounded!=np.floor(base/128+.5)))
    saving=sum(savings[p] for p in pairs)
    score=mse+.002*crossings-.00009*saving-.00002*len(pairs)+.00005*abs(bias)
    return score,delta,{'mse':mse,'bias':bias,'crossing_rate':crossings,'cone_saving':saving}

rank=sorted(slots,key=lambda p:(predict([p])[0],-savings[p],p))
sets=[];seen=set()
def offer(pairs):
    s=tuple(sorted(set(pairs)))
    if s and len(s)<=24 and s not in seen:seen.add(s);sets.append(s)
for k in (1,2,3,4,6,8,10,12,16,20,24):
    offer(rank[:k]);offer(rank[::2][:k]);offer(rank[1::3][:k])
for upper in range(4,11):
    offer([p for p in rank if 3<=p[0]<=upper][:24])
    offer([p for p in slots if 3<=p[0]<=upper][:24])
# Repeated-use nodes and sparse low-weight placements.
for node in set(slots.values()):
    repeated=[p for p,v in slots.items() if v==node]
    if len(repeated)>1:offer(repeated)
beam=[()]
for depth in range(1,25):
    if remaining()<130:break
    next_beam=[]
    for seed in beam:
        for pair in rank[:min(len(rank),14+depth)]:
            if pair not in seed:
                s=tuple(sorted(seed+(pair,)))
                next_beam.append((predict(s)[0],s))
    next_beam.sort();beam=[x for _,x in next_beam[:4]]
    if beam:offer(beam[0])
for restart in range(12):
    if remaining()<130:break
    current=set(rng.sample(rank,min(24,2+restart)))
    for iteration in range(18):
        if remaining()<130:break
        pair=rng.choice(rank)
        proposed=current.symmetric_difference({pair})
        if 0<len(proposed)<=24 and predict(proposed)[0]<predict(current)[0]:current=proposed
    offer(current)
for s in list(sets):
    if len(s)>5 and remaining()>130:
        current=set(s)
        for _ in range(min(4,len(s)-1)):
            current.remove(min(current,key=lambda x:predict(current-{x})[0]))
        offer(current)
sets.sort(key=lambda x:(predict(x)[0]-.00003*len(x),len(x)))

# Retained semantic input signals selected for inexpensive observation.
features=[(name,bit,bus[bit]) for name,bus in (('a',a),('b',b),('c',c),('d',d)) for bit in range(7)]

def compensation(pairs,delta):
    residual=base-delta
    actions=[]
    # Coordinate-descent/decision-stump search over raw inputs and shallow
    # shared 2-input Boolean predicates, including repeated action columns.
    options=[('one',None,None)]
    options += [('bit',i,None) for i in range(len(features))]
    for i in range(len(features)):
        for j in range(i+1,len(features)):
            if features[i][0]==features[j][0] and abs(features[i][1]-features[j][1])<=2:
                options.extend((op,i,j) for op in ('and','or','xor'))
    for step in range(3):
        if remaining()<100:break
        before=np.mean((ref-np.floor(residual/128+.5))**2)
        ranked=[]
        for col in (4,5,6,7,8,9,10,11):
            for kind,i,j in options:
                if kind=='one': values=1
                elif kind=='bit': values=vec[features[i][2]].astype(np.int32)
                else:
                    v=vec[features[i][2]].astype(np.int32);w=vec[features[j][2]].astype(np.int32)
                    values={'and':np.bitwise_and,'or':np.bitwise_or,'xor':np.bitwise_xor}[kind](v,w)
                prediction=np.floor((residual+values*(1<<col))/128+.5)
                mse=float(np.mean((ref-prediction)**2))
                ranked.append((mse+.000012*col+.00004*(kind in ('xor','and','or'))+.00001*step,mse,col,kind,i,j,values))
        if not ranked:break
        _,mse,col,kind,i,j,values=min(ranked,key=lambda v:v[0])
        if mse>=before-1e-6:break
        actions.append((col,kind,i,j))
        residual=residual+values*(1<<col)
    return actions,float(np.mean((ref-np.floor(residual/128+.5))**2))

original_body=text[text.index('        del columns[3][1]',start_method):text.index('        return columns',start_method)]
def source_text(pairs,actions):
    lines=['    def _product_columns(self, a, b, c, d, zero, one):',
           '        """Delete original weighted slots and add local compensation before compression.',
           '        The parent compressor and output assembly remain unchanged.',
           '        """',
           '        columns = self._product_columns_before_compensation(a, b, c, d, zero, one)']
    lines.extend(original_body.splitlines())
    for col,pos in sorted(pairs,reverse=True):lines.append(f'        del columns[{col}][{pos}]')
    for col,kind,i,j in actions:
        def expr(k):return f'{features[k][0]}[{features[k][1]}]'
        action='one' if kind=='one' else expr(i) if kind=='bit' else f'self._{kind}({expr(i)}, {expr(j)})'
        lines.append(f'        columns[{col}].append({action})')
    lines.append('        return columns')
    return head+'\n'.join(lines)+'\n'+footer

def evaluate_subset(circuit,samples):
    raw=np.asarray(circuit.simulate_many(samples.tolist()),dtype=float)
    reference=(samples[:,0].astype(float)*samples[:,1]+samples[:,2].astype(float)*samples[:,3])/128
    return float(20*np.log10(np.linalg.norm(reference-np.floor(raw/128+.5))/np.linalg.norm(reference)))

for pairs in sets:
    if len(manifest['trials'])>=80 or remaining()<105:break
    idx=len(manifest['trials']);trial=EXP/'trials'/f'trial_{idx:03d}'
    trial.mkdir(parents=True,exist_ok=True)
    try:
        score,delta,proxy=predict(pairs)
        actions,mse=compensation(pairs,delta)
        candidate=trial/'candidate.py';candidate.write_text(source_text(pairs,actions))
        spec=importlib.util.spec_from_file_location(f'wide_trial_{idx}',candidate)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        circuit=module.build_circuit();circuit.validate()
        cost=float(circuit.gatecost().total)
        evm=evaluate_subset(circuit,small)
        result={'index':idx,'path':str(candidate),'deletions':[list(p) for p in pairs],
                'observations':[[features[i][0],features[i][1]] for _,kind,i,j in actions if i is not None],
                'compensation':[{'column':col,'kind':kind,'features':[[features[k][0],features[k][1]] for k in (i,j) if k is not None]} for col,kind,i,j in actions],
                'seed':budget['seed'],'proxy':proxy,'proxy_score':score,'compensated_proxy_mse':mse,
                'screen_evm_db':evm,'gate_cost':cost,'partial_product_count':circuit.partial_product_count}
        if remaining()>75 and evm < -57.46 and (cost<982 or circuit.partial_product_count<91):
            result['validation_evm_db']=evaluate_subset(circuit,medium)
            if result['validation_evm_db']<-57.55:manifest['finalists'].append(idx)
    except TimeoutError:break
    except Exception as e:result={'index':idx,'deletions':[list(p) for p in pairs],'error':repr(e)}
    (trial/'metrics.json').write_text(json.dumps(result,indent=2)+'\n')
    manifest['trials'].append(result);persist()
    print(idx,'deletions',len(pairs),'cost',result.get('gate_cost'),'evm',result.get('screen_evm_db'),'validation',result.get('validation_evm_db'),'error',result.get('error'),flush=True)
manifest['search_finished_monotonic']=time.monotonic()
manifest['remaining_seconds']=remaining();persist()
print('FINISHED',len(manifest['trials']),'finalists',manifest['finalists'],'remaining',remaining(),flush=True)
