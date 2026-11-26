"""Deadline-persistent deterministic heuristic wide deletion search on the fixed stimulus."""
import json, time, os, sys, random
from pathlib import Path
import numpy as np
HERE=Path('/home/guoliang/multiplier/experiments/7/candidate_g0007_0005')
ROOT=HERE.parents[2]
STATE=HERE/'deadline.json'
if STATE.exists():
    state=json.loads(STATE.read_text())
    assert state['boot_id']==Path('/proc/sys/kernel/random/boot_id').read_text().strip()
else:
    start=time.monotonic()
    state={'start':start,'deadline':start+30*60,'boot_id':Path('/proc/sys/kernel/random/boot_id').read_text().strip(),'seed':713005}
    STATE.write_text(json.dumps(state,indent=2)+'\n')
deadline=state['deadline']
sys.path[:0]=[str(ROOT),str(ROOT.parent),os.environ.get('OPEN_QUESTION_SOLVER_ROOT','/home/guoliang/open_question_solver')]
import eval as ev
Parent=ev.load_module(HERE/'parent.py').Candidate
class Inspect(Parent):
    def _compress_columns(self):
        self.original=[list(bucket) for bucket in self._columns]
        super()._compress_columns()
parent=Inspect()._build_circuit()
original=parent.original
assert parent.partial_product_count==92
samples=ev.load_stimulus(ROOT/'stimulus.npy',num_inputs=4)
rng=np.random.default_rng(state['seed'])
indices=rng.permutation(len(samples))
screen=indices[:2048]
validation=indices[:12288]
# Vectorized evaluation of original pre-compression signals, from the fixed workload.
def signal_values(rows):
    values=[None]*len(parent.nodes)
    ones=np.ones(len(rows),dtype=np.uint8)
    for bus in range(4):
        for bit in range(9):
            values[parent.input_ids[9*bus+bit]]=((samples[rows,bus]>>bit)&1).astype(np.uint8)
    for i,node in enumerate(parent.nodes):
        if values[i] is not None: continue
        kind=node.kind
        if kind=='ZERO': values[i]=ones*0
        elif kind=='ONE': values[i]=ones
        elif kind=='NOT': values[i]=1^values[node.inputs[0]]
        elif kind in ('AND','OR','XOR'):
            x,y=(values[j] for j in node.inputs)
            values[i]= x&y if kind=='AND' else x|y if kind=='OR' else x^y
        elif kind=='MUX_XOR':
            a,b,c,d,e=(values[j] for j in node.inputs)
            values[i]=e^((a&b)|(c&d))
        else: raise ValueError(kind)
    return values
values=signal_values(screen)
slots=[(col,pos,node) for col in range(3,11) for pos,node in enumerate(original[col]) if node not in (parent._zero,parent._one)]
slot_vectors={(col,pos):values[node].astype(np.int32)*(1<<col) for col,pos,node in slots}
raw_parent=np.asarray(parent.simulate_many(samples[screen].tolist()),dtype=np.int32)
ref=(samples[screen,0]*samples[screen,1]+samples[screen,2]*samples[screen,3])/128.
uses={node:sum(bucket.count(node) for bucket in original) for _,_,node in slots}
# Proxy explicitly prices remaining rounded error, bias, crossings, repeated sharing,
# deletion size and compensation complexity; never accepts a circuit on proxy alone.
def proxy(deletions, additions=()):
    delta=-sum((slot_vectors[s] for s in deletions),np.zeros(len(screen),dtype=np.int32))
    for col,vector in additions: delta=delta+(1<<col)*vector
    residual=ref-np.floor((raw_parent+delta)/128.+.5)
    mse=float(np.mean(residual*residual))
    unique=sum(uses[n]==1 for c,p,n in slots if (c,p) in deletions)
    crossings=int(np.count_nonzero(np.floor((raw_parent+delta)/128.+.5)!=np.floor(raw_parent/128.+.5)))
    score=mse-.000035*len(deletions)-.000025*unique+.0001*len(additions)
    return score,{'proxy_mse':mse,'residual_bias':float(np.mean(residual)),'residual_variance':float(np.var(residual)),'quantization_crossings':crossings,'exclusive_slot_cones':unique}
# Compact retained pre-compression observations: bus leaves; shared gates are
# generated only inside _product_columns, never by replaying completed DAGs.
observations=[]
for bus in range(4):
    for bit in range(5):
        name='abcd'[bus]+'['+str(bit)+']'
        node=parent.input_ids[bus*9+bit]
        observations.append((name,values[node].astype(np.int32)))
# Conditional mean / median single-bit correction, coordinate descent and
# optional shared two-input predicates; nonconsecutive/repeated columns allowed.
def compensate(deletion):
    residual=-sum((slot_vectors[s] for s in deletion),np.zeros(len(screen),dtype=np.int32))
    result=[]
    choices=[('one',np.ones(len(screen),dtype=np.int32),0.)]
    choices += [(expr,vector,.00007) for expr,vector in observations]
    choices += [('self._not('+expr+')',1-vector,.00008) for expr,vector in observations]
    # Search two-input stumps among the best bus observations for shared logic.
    for i in range(12):
        for j in range(i+1,12):
            a,x=observations[i]; b,y=observations[j]
            choices.extend([('self._and('+a+', '+b+')',x&y,.00012),
                            ('self._or('+a+', '+b+')',x|y,.00012),
                            ('self._xor('+a+', '+b+')',x^y,.00025)])
    initial=proxy(deletion)[1]['proxy_mse']
    for _ in range(3):
        if time.monotonic()+5>=deadline: break
        best=(initial-.00002,None)
        for col in range(3,12):
            for expr,vec,complexity in choices:
                error=ref-np.floor((raw_parent+residual+(1<<col)*vec)/128.+.5)
                cost=float(np.mean(error*error))+complexity+.00009*(len(result)+1)
                if cost<best[0]: best=(cost,(col,expr,vec))
        if best[1] is None: break
        col,expr,vec=best[1]
        result.append((col,expr))
        residual+=(1<<col)*vec
        initial=best[0]
    return result,initial
source=(HERE/'parent.py').read_text()
anchor='        return columns\n\ndef build_circuit():'
assert anchor in source
def render(deletions,compensation):
    lines=['        # Wide mutation: delete original (column, position) slots, in reverse position order.']
    lines += [f'        del columns[{col}][{pos}]' for col,pos in sorted(deletions,key=lambda s:(s[0],-s[1]))]
    lines += [f'        columns[{col}].append({expr})' for col,expr in compensation]
    return source.replace(anchor,'\n'.join(lines)+'\n'+anchor,1)
def evaluate_subset(path,rows):
    circuit=ev.load_module(path).build_circuit()
    circuit.validate()
    raw=np.asarray(circuit.simulate_many(samples[rows].tolist()),dtype=np.int64)
    f=(samples[rows,0]*samples[rows,1]+samples[rows,2]*samples[rows,3])/128.
    err=f-np.floor(raw/128.+.5)
    db=float(20*np.log10(np.linalg.norm(err)/np.linalg.norm(f)))
    return {'evm_db':db,'gate_cost':circuit.gatecost().total,'partial_product_count':circuit.partial_product_count,'mse':float(np.mean(err*err))}
ordered=list(slot_vectors)
ranked=sorted(ordered,key=lambda s:proxy((s,))[0])
patterns=[]
randomizer=random.Random(state['seed'])
for length in (2,4,6,8,10,12,16,20,24):
    patterns += [tuple(ordered[:length]),tuple(ranked[:length])]
    for start_pos in range(0,min(10,len(ordered)-length),2): patterns.append(tuple(ordered[start_pos:start_pos+length]))
for col in range(3,11):
    patterns.append(tuple(s for s in ordered if s[0] in (col,col+1))[:24])
# Seeded greedy beam expansion and backward deletion; restart diversity.
beam=[tuple()]
for depth in (2,4,6,9,12,16,20,24):
    if time.monotonic()>=deadline: break
    expanded=[]
    for current in beam:
        for j in range(9):
            new=tuple(sorted(set(current)|set(ranked[j*2:j*2+max(1,depth-len(current))])))
            if new and len(new)<=24: expanded.append(new)
    beam=sorted(set(expanded),key=lambda x:proxy(x)[0])[:4]
    patterns.extend(beam)
    patterns.extend([tuple(s for s in candidate if s!=drop) for candidate in beam for drop in candidate[:2]])
for _ in range(12):
    basket=ordered.copy();randomizer.shuffle(basket)
    patterns.append(tuple(basket[:randomizer.randrange(5,25)]))
patterns=sorted(set(tuple(sorted(set(p))) for p in patterns if p and len(set(p))<=24),key=lambda x:proxy(x)[0])
selected=[]
for low,high in ((1,4),(5,8),(9,12),(13,16),(17,20),(21,24)):
    selected += [p for p in patterns if low<=len(p)<=high][:12]
manifest={'seed':state['seed'],'start':state['start'],'deadline':deadline,'workload':str(ROOT/'stimulus.npy'),
          'parent':{'gate_cost':996.8,'evm_db':-57.99331559074916,'partial_product_count':92},
          'original_columns':original,'trial_limit':80,'trials':[]}
(HERE/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
best=None
for number,deletions in enumerate(selected[:80]):
    if time.monotonic()+15>=deadline: break
    trial=HERE/f'trial_{number:03d}'; trial.mkdir(exist_ok=True)
    correction,score=compensate(deletions)
    if time.monotonic()+13>=deadline: break
    path=trial/'candidate.py';path.write_text(render(deletions,correction))
    entry={'id':number,'deletions':deletions,'observations':[name for name,_ in observations],
           'compensation':correction,'compensated_proxy_mse':score,'proxy':proxy(deletions)[1],'path':str(path)}
    try:
        entry['screen']=evaluate_subset(path,screen)
        if entry['screen']['evm_db']<-56.8 and (entry['screen']['gate_cost']<996.8 or entry['screen']['partial_product_count']<92) and time.monotonic()+15<deadline:
            entry['validation']=evaluate_subset(path,validation)
            v=entry['validation']
            if v['evm_db']<-57.4 and (best is None or (v['gate_cost'],v['evm_db'],v['partial_product_count'])<(best['validation']['gate_cost'],best['validation']['evm_db'],best['validation']['partial_product_count'])): best=entry
    except Exception as error: entry['exception']=repr(error)
    manifest['trials'].append(entry)
    manifest['best_shortlist']=best
    (HERE/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(number,len(deletions),correction,entry.get('screen'),flush=True)
# Targeted second beam: avoid compensation slots and target the quantization-mask
# boundary, with singletons, greedy pairs, and selective constant/stump actions.
if time.monotonic()+25<deadline:
    manifest['targeted_trials']=[]
    seeds=sorted(ordered,key=lambda s:(s[0],s[1]))
    targeted=[]
    for x in seeds[:28]:
        targeted.append(((x,),[]))
    for x in seeds[:16]:
        for y in seeds[:16]:
            if x<y and (x[0]<=5 or y[0]<=5): targeted.append(((x,y),[]))
    targeted=sorted(targeted,key=lambda item:proxy(item[0])[0])[:60]
    for i,(deletions,compensation) in enumerate(targeted):
        if time.monotonic()+20>=deadline or len(manifest['trials'])+len(manifest['targeted_trials'])>=80: break
        folder=HERE/f'targeted_{i:03d}';folder.mkdir(exist_ok=True)
        path=folder/'candidate.py';path.write_text(render(deletions,compensation))
        entry={'id':i,'deletions':deletions,'compensation':compensation,'proxy':proxy(deletions)[1],'path':str(path)}
        try:
            entry['screen']=evaluate_subset(path,screen)
            if entry['screen']['evm_db']<-57.0 and time.monotonic()+15<deadline:
                entry['validation']=evaluate_subset(path,validation)
        except Exception as error:entry['exception']=repr(error)
        manifest['targeted_trials'].append(entry)
        (HERE/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        print('target',i,deletions,entry.get('screen'),flush=True)
(HERE/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print('SHORTLIST',best and best['path'],'TRIALS',len(manifest['trials']),flush=True)
