"""Deterministic deadline-persistent wide partial-product mutation search."""
import importlib.util
import json
from pathlib import Path
import random
import time
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
D=json.loads((HERE/'deadline.json').read_text())
start,deadline=D['start'],D['deadline']
SEED=100008
rng=random.Random(SEED)
STIM=np.load(ROOT/'stimulus.npy',mmap_mode='r')
POP=[tuple(r['objectives']) for r in json.loads((ROOT/'generations/pareto_archive/archive.json').read_text())['records']]
PARENT=(HERE/'parent.py').read_text()
PREFIX,TAIL=PARENT.split('    def _product_columns(self, a, b, c, d, zero, one):',1)
OLD,SUFFIX=TAIL.split('\ndef build_circuit():',1)
PREFIX+='    def _parent_product_columns(self, a, b, c, d, zero, one):'+OLD
SUFFIX='\ndef build_circuit():'+SUFFIX

def remaining():return deadline-time.monotonic()
def load(path):
    spec=importlib.util.spec_from_file_location('trial_candidate',path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod.Candidate()

parent=load(HERE/'parent.py');a,b,c,d,z,o=parent.setup()
columns=parent._product_columns(a,b,c,d,z,o)
assert sum(map(len,columns))==91
slots=[(col,pos) for col in range(4,11) for pos in range(len(columns[col]))]
(HERE/'original_columns.json').write_text(json.dumps([{'col':k,'ids':list(v),'kinds':[parent.nodes[n].kind for n in v]} for k,v in enumerate(columns)],indent=2)+'\n')
# Every screening point comes directly from the configured evaluator workload.
indices=np.linspace(0,len(STIM)-1,3072,dtype=np.int64)
valid=STIM[indices].tolist();small=valid[:768]
ref=np.array([(x[0]*x[1]+x[2]*x[3])/128 for x in valid],dtype=np.float64)
base=load(HERE/'parent.py')._build_circuit()
base_raw=np.asarray(base.simulate_many(valid),dtype=np.int64)
from tools.circuit_kit.circuit.multiplier.tap2_9bit_multiplier import _simulate_packed_values
features={(col,pos):columns[col][pos] for col,pos in slots}
for bus,bits in (('a',a),('b',b),('c',c),('d',d)):
    for bit in range(6):features[(bus,bit)]=bits[bit]
values={i:np.empty(len(valid),dtype=np.uint8) for i in set(features.values())}
for first in range(0,len(valid),64):
    chunk=valid[first:first+64];v=_simulate_packed_values(parent,chunk,input_width=9)
    for node in values:values[node][first:first+len(chunk)]=[(v[node]>>j)&1 for j in range(len(chunk))]

def proxy(raw):
    err=ref-np.floor(raw/128+0.5)
    return float(np.mean(err*err))
obs=sorted(features,key=lambda x:(0 if isinstance(x[0],str) else 1,str(x)))
def expr(key):
    if key is None:return 'one'
    if isinstance(key[0],str):return key[0]+f'[{key[1]}]'
    return f'original[{key[0]}][{key[1]}]'
def make_source(deletions,actions):
    lines=['    def _product_columns(self, a, b, c, d, zero, one):',
           '        """Remove original weighted slots; add local precompression correction."""',
           '        columns = self._parent_product_columns(a, b, c, d, zero, one)',
           '        original = [tuple(bucket) for bucket in columns]']
    for col,pos in sorted(deletions,reverse=True):lines.append(f'        del columns[{col}][{pos}]')
    for col,key,inv in actions:
        signal=expr(key)
        if inv:signal=f'self._not({signal})'
        lines.append(f'        columns[{col}].append({signal})')
    lines.append('        return columns')
    return PREFIX+'\n'.join(lines)+'\n'+SUFFIX

def action_search(deletions,max_actions):
    removed=sum((values[columns[col][pos]].astype(np.int64)<<col) for col,pos in deletions)
    raw=base_raw-removed;actions=[];forbidden=set(deletions)
    candidates=[]
    for col in range(4,11):
        candidates.append((col,None,False,np.ones(len(valid),dtype=np.int64)<<col))
        for key in obs:
            if key in forbidden:continue
            signal=values[features[key]].astype(np.int64)
            candidates.append((col,key,False,signal<<col))
            candidates.append((col,key,True,(1-signal)<<col))
    current=proxy(raw)
    for step in range(max_actions):
        if remaining()<70:break
        best=(current,None,None)
        for col,key,inv,delta in candidates:
            score=proxy(raw+delta)+0.00000015*(step+1)+(0.00000012 if inv else 0)
            if score<best[0]-1e-10:best=(score,(col,key,inv),delta)
        if best[1] is None:break
        current,act,delta=best;actions.append(act);raw=raw+delta
    return actions,current

manifest={'seed':SEED,'start':start,'deadline':deadline,
          'parent':{'gate_cost':965.2,'evm_db':-57.65277192275167,'partial_product_count':91},
          'population':POP,'trials':[],'finalists':[]}
def save():(HERE/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
save()
node_count={n:sum(bucket.count(n) for bucket in columns) for n in values}
def rank_seed(slot):
    col,pos=slot;signal=values[columns[col][pos]].astype(np.int64)
    return proxy(base_raw-(signal<<col))-proxy(base_raw)-0.0000015*node_count[columns[col][pos]]
ranked=sorted(slots,key=rank_seed)
seeds=[]
for offset in range(0,24,3):seeds.append(tuple(ranked[offset:offset+2]))
for col in range(4,10):seeds.append(tuple(s for s in slots if s[0]==col)[:3])
for col in (5,6,7,8):seeds.append(tuple(s for s in slots if s[0] in (col,col+2) and s[1]%3==0)[:3])
for n in set(columns[c][p] for c,p in slots):
    group=tuple(s for s in slots if columns[s[0]][s[1]]==n)
    if len(group)>1:seeds.append(group)
seeds=list(dict.fromkeys(tuple(sorted(set(s))) for s in seeds if s))
best=None;trials=0
for width in (1,2,3,4,5,6,8,10,12,16,20,24):
    if remaining()<75 or trials>=80:break
    candidates=[]
    for seed in seeds[:12]:
        curr=set(sorted(seed,key=rank_seed)[:width])
        while len(curr)<width and remaining()>75:
            pool=[s for s in ranked[:min(len(slots),35+width)] if s not in curr]
            if not pool:break
            options=rng.sample(pool,min(12,len(pool)))
            chosen=min(options,key=lambda s:proxy(base_raw-sum((values[columns[c][p]].astype(np.int64)<<c) for c,p in curr|{s})))
            curr.add(chosen)
        if len(curr)==width:candidates.append(tuple(sorted(curr)))
    for restart in range(3):
        if remaining()<75:break
        curr=set(rng.choice(seeds)[:width]);pool=list(slots);rng.shuffle(pool)
        curr.update(pool[:max(0,width-len(curr))]);curr=set(sorted(curr)[:width])
        if len(curr)==width:candidates.append(tuple(sorted(curr)))
    candidates=list(dict.fromkeys(candidates));short=[]
    for deletion in candidates:
        if remaining()<75:break
        actions,score=action_search(deletion,min(8,1+width//3))
        short.append((score+len(actions)*0.0000002-width*0.0000003,deletion,actions))
    short.sort(key=lambda x:x[0])
    for ps,deletion,actions in short[:min(4,80-trials)]:
        if remaining()<75 or trials>=80:break
        num=trials;trials+=1;folder=HERE/f'trial_{num:03d}';folder.mkdir(exist_ok=True)
        path=folder/'candidate.py';path.write_text(make_source(deletion,actions))
        rec={'id':num,'removed_original_slots':deletion,'observations':[str(x[1]) for x in actions],
             'compensation':[(x[0],str(x[1]),x[2]) for x in actions], 'proxy':ps,'width':width,'path':str(path)}
        try:
            cand=load(path)._build_circuit();cand.validate()
            weighted=cand.gatecost().total;count=cand.partial_product_count
            rec.update(gate_cost=weighted,partial_product_count=count)
            if weighted>=965.2 and count>=91:rec['screen']='cost-and-count-dominated'
            else:
                raw=np.asarray(cand.simulate_many(small))
                err=ref[:len(small)]-np.floor(raw/128+0.5)
                evm=20*np.log10(np.linalg.norm(err)/np.linalg.norm(ref[:len(small)]))
                rec['screen_evm_db']=float(evm)
                if evm< -57.38:
                    raw=np.asarray(cand.simulate_many(valid))
                    err=ref-np.floor(raw/128+0.5)
                    evm=20*np.log10(np.linalg.norm(err)/np.linalg.norm(ref))
                    rec['validation_evm_db']=float(evm)
                    if evm< -57.48 and (best is None or weighted<best['gate_cost'] or count<best['partial_product_count']):
                        best=rec.copy();manifest['reserved_finalist']=best
                else:rec['screen']='rejected-screen'
        except Exception as e:rec['error']=repr(e)
        manifest['trials'].append(rec);save()
        print('trial',num,'width',width,'cost',rec.get('gate_cost'),'count',rec.get('partial_product_count'),
              'evm',rec.get('validation_evm_db',rec.get('screen_evm_db')),'remaining',round(remaining()),flush=True)
manifest['search_stopped']=time.monotonic();manifest['trial_count']=trials
save();print('search done',trials,'reserved',best,'remaining',remaining(),flush=True)
