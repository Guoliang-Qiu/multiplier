"""Deterministic 30-minute search over original weighted partial-product slots.

All samples come exclusively from the configured official stimulus. Proxy ranks
sets; actual constructed circuits supply screen, validation and full metrics.
"""
import importlib.util
import json
import pathlib
import random
import subprocess
import sys
import time
import numpy as np

ROOT=pathlib.Path('/home/guoliang/multiplier')
HERE=ROOT/'experiments/13/candidate_g0013_0006'
DEADLINE=json.loads((HERE/'deadline.json').read_text())['deadline']
SEED=130006
rng=random.Random(SEED)
sys.path.insert(0,str(ROOT.parent/'open_question_solver'))
from tools.circuit_kit.circuit.multiplier.tap2_9bit_multiplier import _simulate_packed_values
parent_source=(HERE/'parent.py').read_text()
prefix=parent_source[:parent_source.index('    def _product_columns_before_compensation_previous(')]
suffix='\ndef build_circuit():\n    return Candidate()._build_circuit()\n'
def load(path):
    spec=importlib.util.spec_from_file_location('trial_'+path.parent.name+'_'+path.stem,path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

parent=load(HERE/'parent.py').Candidate()
a,b,c,d,z,o=parent.setup()
original=parent._product_columns_before_compensation(a,b,c,d,z,o)
slots=[(col,pos,node) for col in range(3,11) for pos,node in enumerate(original[col]) if (col,pos) not in ((3,0),(3,1))]
fixed=np.load(ROOT/'stimulus.npy',mmap_mode='r')
indices=np.unique(np.r_[np.arange(0,len(fixed),257),np.arange(31,len(fixed),263)])
inputs=fixed[indices].tolist()
x=fixed[indices].astype(np.int64)
reference=(x[:,0]*x[:,1]+x[:,2]*x[:,3])/128
norm=np.linalg.norm(reference)
features={}
for letter,operand in enumerate((a,b,c,d)):
    for bit in range(5):features['abcd'[letter]+str(bit)]=((x[:,letter]>>bit)&1).astype(np.uint8)
signals=np.zeros((len(slots),len(inputs)),dtype=np.uint8)
for start in range(0,len(inputs),64):
    chunk=inputs[start:start+64]
    values=_simulate_packed_values(parent,chunk,input_width=9)
    for i,(col,pos,node) in enumerate(slots):
        word=values[node]
        signals[i,start:start+len(chunk)]=[(word>>k)&1 for k in range(len(chunk))]
        if col<=8:features['slot%d_%d'%(col,pos)]=signals[i]
full_parent=load(HERE/'parent.py').build_circuit()
parent_raw=np.asarray(full_parent.simulate_many(inputs),dtype=np.int64)
print('original columns',list(map(len,original)),'screen size',len(inputs),flush=True)

# The inherited parent deletes (3,0), (3,1); its intermediate G(X)
# is immediately deleted at (4,6), leaving a constant at column four.
def source(extra,comp):
    removed={(3,0),(3,1)}|set(extra)
    lines=['    def _product_columns(self, a, b, c, d, zero, one):',
           '        """Delete original weighted positions and add explicit compensation."""',
           '        columns = self._product_columns_before_compensation(a,b,c,d,zero,one)']
    if any(name.startswith('slot') for col,name in comp):lines.append('        observed = [row[:] for row in columns]')
    for col,pos in sorted(removed,reverse=True):lines.append(f'        del columns[{col}][{pos}]')
    lines.append('        columns[4].append(one)')
    for col,name in comp:
        if name=='one':expr='one'
        elif name.startswith('slot'):
            ci,pi=map(int,name[4:].split('_'));expr=f'observed[{ci}][{pi}]'
        elif name.startswith('~'):expr=f'self._not({name[1]}[{name[2:]}])'
        else:expr=f'{name[0]}[{name[1:]}]'
        lines.append(f'        columns[{col}].append({expr})')
    lines.append('        return columns')
    return prefix+'\n'.join(lines)+'\n'+suffix

def proxy(group):
    subset=[i for i,(col,pos,_) in enumerate(slots) if (col,pos) in group]
    delta=sum((signals[i].astype(np.int32)<<slots[i][0] for i in subset),np.zeros(len(inputs),dtype=np.int32))
    quant=np.floor((parent_raw-delta)/128+0.5)
    error=reference-quant
    # Rounded-boundary crossings, mean bias, variance, reachable cone savings.
    score=np.mean(error*error)+0.002*abs(error.mean())-0.00001*len(group)
    return score,delta

def compensate(delta,group):
    choices=[('one',np.ones(len(inputs),dtype=np.uint8),0)]
    choices += [(name,arr,0 if name[0] in 'abcd' else 2) for name,arr in features.items()
                if not name.startswith('slot') or tuple(map(int,name[4:].split('_'))) not in group]
    choices += [('~'+name,1-arr,0.1) for name,arr in features.items() if name[0] in 'abcd' and name[1:].isdigit()]
    def value(actions):
        corrected=parent_raw-delta
        for col,name,arr,cost in actions:corrected=corrected+(arr.astype(np.int32)<<col)
        err=reference-np.floor(corrected/128+0.5)
        return np.mean(err*err)+sum(0.000008*(1+cost)+0.000003*col for col,name,arr,cost in actions)
    actions=[];current=value(actions)
    # Coordinate-wise conditional mean/nearest-action search including repeated
    # and nonconsecutive columns; retain only strictly helpful decisions.
    for iteration in range(5):
        if time.monotonic()>=DEADLINE:break
        best=(current,None)
        for col in (4,5,6,7,8,9,10):
            if time.monotonic()>=DEADLINE:break
            for name,arr,cost in choices:
                score=value(actions+[(col,name,arr,cost)])
                if score<best[0]-0.0000001:best=(score,(col,name,arr,cost))
        if best[1] is None:break
        actions.append(best[1]);current=best[0]
    return [(col,name) for col,name,arr,cost in actions],current

positions=[(col,pos) for col,pos,node in slots]
proposals=[]
for count in (1,2,3,4,6,8,12,16,20,24):
    for start in range(0,len(positions)-count+1,max(1,count//2)):
        proposals.append(tuple(positions[start:start+count]))
# Bias-ranked greedy beam expansion, backward deletion, and random restarts.
beam=[tuple()]
for size in range(1,25):
    if time.monotonic()>=DEADLINE:break
    expansions=set()
    for group in beam:
        for pos in positions:
            if pos not in group:expansions.add(tuple(sorted(group+(pos,))))
    beam=[group for score,group in sorted((proxy(group)[0],group) for group in expansions)[:5]]
    if size in (1,2,3,4,6,8,12,16,20,24):proposals.extend(beam)
for restart in range(22):
    if time.monotonic()>=DEADLINE:break
    group=set(rng.sample(positions,rng.choice((2,4,6,8,12,16,20,24))))
    for step in range(35):
        if time.monotonic()>=DEADLINE:break
        trial=group.symmetric_difference(rng.sample(positions,rng.choice((1,2,3))))
        if 1<=len(trial)<=24 and proxy(trial)[0]<proxy(group)[0]:group=trial
    proposals.append(tuple(sorted(group)))
by_node={}
for col,pos,node in slots:by_node.setdefault(node,[]).append((col,pos))
proposals += [tuple(places) for places in by_node.values() if len(places)>1]
proposals += [tuple(sorted(rng.sample(positions,size))) for size in (3,6,10,14,18,24) for _ in range(3)]
proposals=sorted(set(proposals),key=lambda group:(len(group)//4,proxy(group)[0]))
archive=json.loads((ROOT/'generations/pareto_archive/archive.json').read_text())['records']
population=[r['objectives'] for r in archive]
for path in (ROOT/'generations/13').glob('candidate*.json'):
    record=json.loads(path.read_text())
    if 'objectives' in record:population.append(record['objectives'])
previous=json.loads((HERE/'manifest.json').read_text())
# Repair and evaluate precisely the already attempted 80 deletion configurations.
proposals=[tuple(map(tuple,record['deletions'])) for record in previous['trials']]
manifest={'seed':SEED,'deadline':DEADLINE,'original_columns':list(map(len,original)),
          'parent':{'gate_cost':1010.6,'evm_db':-58.18330682718984,'partial_product_count':93},
          'population_objectives':population,'initial_invalid_trials':previous['trials'],'trials':[],'winner':None}
(HERE/'trials').mkdir(exist_ok=True)
def save():(HERE/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
save()
for group in proposals:
    if time.monotonic()+65>=DEADLINE or len(manifest['trials'])>=80:break
    group=set(group)
    score,delta=proxy(group)
    comp,predicted=compensate(delta,group)
    if time.monotonic()+65>=DEADLINE:break
    directory=HERE/'trials'/('%03d'%len(manifest['trials']))
    directory.mkdir(exist_ok=True)
    path=directory/'candidate.py';path.write_text(source(group,comp))
    rec={'deletions':sorted(map(list,group)),'compensation':comp,'proxy':score,
         'compensated_proxy':predicted,'path':str(path),'seed':SEED}
    try:
        circuit=load(path).build_circuit();circuit.validate()
        cost=circuit.gatecost().total;count=circuit.partial_product_count
        raw=np.asarray(circuit.simulate_many(inputs),dtype=np.int64)
        q=np.floor(raw/128+0.5)
        evm=20*np.log10(np.linalg.norm(reference-q)/norm)
        rec.update(gate_cost=cost,partial_product_count=count,screen_evm=evm)
        if evm< -57.48 and cost<1010.6 and count<93:
            big=fixed[::31][:32768].astype(np.int64)
            raw2=np.asarray(circuit.simulate_many(big.tolist()),dtype=np.int64)
            ref2=(big[:,0]*big[:,1]+big[:,2]*big[:,3])/128
            validation=20*np.log10(np.linalg.norm(ref2-np.floor(raw2/128+0.5))/np.linalg.norm(ref2))
            rec['validation_evm']=validation
            if validation< -57.62 and time.monotonic()+65<DEADLINE:
                result=subprocess.run([sys.executable,str(ROOT/'eval.py'),str(path),'--stimulus-file',str(ROOT/'stimulus.npy')],capture_output=True,text=True,timeout=min(85,DEADLINE-time.monotonic()-2))
                if result.returncode:raise RuntimeError(result.stderr)
                rec['full']=json.loads(result.stdout)
                vector=[cost,rec['full']['evm_db'],count]
                rec['nondominated']=vector[1]<-57.6 and not any(all(p<=v for p,v in zip(entry,vector)) for entry in population)
                best=manifest['winner']
                if rec['nondominated'] and (best is None or cost<best['gate_cost'] or (cost==best['gate_cost'] and vector[1]<best['full']['evm_db'])):
                    manifest['winner']=rec
    except Exception as error:rec['error']=repr(error)
    manifest['trials'].append(rec);save()
    print(len(manifest['trials']),rec.get('gate_cost'),rec.get('screen_evm'),rec.get('validation_evm'),rec.get('full',{}).get('evm_db'),flush=True)
manifest['finished_at']=time.monotonic();save()
print('winner',manifest['winner'],flush=True)
