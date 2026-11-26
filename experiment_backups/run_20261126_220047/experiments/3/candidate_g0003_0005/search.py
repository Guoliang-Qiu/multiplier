"""Deterministic wide deletion and pre-compression compensation search.
Only the configured external stimulus is used; proxy never proves EVM.
"""
import importlib.util
import json
from pathlib import Path
import random
import sys
import time
import numpy as np

ROOT=Path('/home/guoliang/multiplier')
EXP=ROOT/'experiments/3/candidate_g0003_0005'
sys.path.insert(0,'/home/guoliang/open_question_solver')
start=time.monotonic()
deadline=start+30*60
seed=203005
rng=random.Random(seed)
text=(EXP/'parent.py').read_text()
prefix=text.split('    def _product_columns(self, a, b, c, d, zero, one):')[0]
footer='\ndef build_circuit():'+text.split('\ndef build_circuit():')[1]
spec=importlib.util.spec_from_file_location('parent',EXP/'parent.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
parent=module.Candidate();a,b,c,d,z,o=parent.setup()
columns=parent._product_columns_before_compensation(a,b,c,d,z,o)
stim=np.load(ROOT/'stimulus.npy',mmap_mode='r')
small=np.asarray(stim[::128],dtype=np.int64)
large=np.asarray(stim[::16],dtype=np.int64)
inputs={'a':a,'b':b,'c':c,'d':d}
values=[]
for i,node in enumerate(parent.nodes):
    k=node.kind
    if k in ('ZERO','ONE'):v=np.full(len(small),int(k=='ONE'),dtype=np.uint8)
    elif k.startswith('IN_'):
        bus=k[-1].lower();bit=inputs[bus].index(i)
        v=((small[:, 'abcd'.index(bus)]>>bit)&1).astype(np.uint8)
    elif k=='NOT':v=1-values[node.inputs[0]]
    elif k=='MUX_XOR':
        x,y,u,w,e=(values[j] for j in node.inputs);v=e^((x&y)|(u&w))
    else:
        x,y=(values[j] for j in node.inputs)
        v={'AND':np.bitwise_and,'OR':np.bitwise_or,'XOR':np.bitwise_xor}[k](x,y)
    values.append(v)
base=module.build_circuit();parent_cost=base.gatecost().total;parent_pp=base.partial_product_count
raw=np.asarray(base.simulate_many(small.tolist()),dtype=np.int64)
ref=(small[:,0]*small[:,1]+small[:,2]*small[:,3]).astype(float)/128
slots=[(c,p) for c in range(4,11) for p in range(len(columns[c])) if (c,p) not in ((4,0),(4,2),(4,3))]
weighted={s:values[columns[s[0]][s[1]]].astype(float)*2**s[0] for s in slots}
freq={}
for bucket in columns:
    for n in bucket:freq[n]=freq.get(n,0)+1
features=[('one',None,np.ones(len(small)))]
for s in slots:
    if s[0]<=9:features.append(('slot',s,values[columns[s[0]][s[1]]].astype(float)))
for bus,bits in inputs.items():
    for bit in range(5):features.append(('input',(bus,bit),values[bits[bit]].astype(float)))
for x,y in (('a','b'),('c','d'),('a','c'),('b','d')):
    for bit in range(3):
        u,v=values[inputs[x][bit]],values[inputs[y][bit]]
        for op,fun in (('and',np.bitwise_and),('or',np.bitwise_or),('xor',np.bitwise_xor)):
            features.append((op,((x,bit),(y,bit)),fun(u,v).astype(float)))
manifest={'seed':seed,'start_monotonic':start,'deadline_monotonic':deadline,
          'stimulus':str(ROOT/'stimulus.npy'),'subset_strides':[128,16,1],
          'parent':{'gate_cost':parent_cost,'evm_db':-57.90019115841574,'partial_product_count':parent_pp},
          'original_column_lengths':[len(x) for x in columns],
          'original_slots_0_to_10':[(c,p) for c in range(11) for p in range(len(columns[c]))],
          'trials':[],'finalists':[]}

def error(ds,actions):
    lost=sum((weighted[s] for s in ds),np.zeros(len(small)))
    gained=sum((features[f][2]*2**col for f,col in actions),np.zeros(len(small)))
    delta=lost-gained
    squared=(ref-np.floor((raw-delta)/128+0.5))**2
    return float(squared.mean()),float(delta.mean()),float(delta.std())

def compensate(ds):
    actions=[];lost=sum((weighted[s] for s in ds),np.zeros(len(small)))
    gained=np.zeros(len(small));current=error(ds,actions)[0]
    for iteration in range(4):
        if time.monotonic()>=deadline:break
        best=None
        for col in range(4,11):
            if time.monotonic()>=deadline:break
            for i,(kind,key,vec) in enumerate(features):
                if kind=='slot' and (key in ds or key[0]>col+3):continue
                if (i,col) in actions:continue
                pred=np.floor((raw-lost+gained+vec*2**col)/128+0.5)
                mse=float(np.mean((ref-pred)**2))
                score=mse+0.0000007*(2 if kind in ('and','or','xor') else 1)
                if best is None or score<best[0]:best=(score,mse,i,col)
        if best is None or best[1]>=current-1e-8:break
        _,current,i,col=best;actions.append((i,col));gained+=features[i][2]*2**col
    return actions

def source(ds,actions):
    lines=['    def _product_columns(self, a, b, c, d, zero, one):',
           '        """Delete original slots and place local compensation before compression."""',
           '        columns = self._product_columns_before_compensation(a, b, c, d, zero, one)',
           '        g_0, g_2 = columns[4][0], columns[4][3]']
    for i,col in actions:
        if features[i][0]=='slot':
            c,p=features[i][1];lines.append(f'        obs_{i} = columns[{c}][{p}]')
    for c in sorted({s[0] for s in ds}|{4}):
        for p in sorted([p for col,p in ds if col==c]+([0,2,3] if c==4 else []),reverse=True):
            lines.append(f'        del columns[{c}][{p}]')
    lines+=['        columns[4].append(g_2)','        columns[5].append(g_0)']
    for i,col in actions:
        kind,key,_=features[i]
        def operand(pair):return f'{pair[0]}[{pair[1]}]'
        if kind=='one':node='one'
        elif kind=='slot':node=f'obs_{i}'
        elif kind=='input':node=operand(key)
        else:node=f'self._{kind}({operand(key[0])}, {operand(key[1])})'
        lines.append(f'        columns[{col}].append({node})')
    lines.append('        return columns')
    return prefix+'\n'.join(lines)+'\n'+footer

def evm(circuit,data):
    raws=np.asarray(circuit.simulate_many(data.tolist()),dtype=np.int64)
    reference=(data[:,0]*data[:,1]+data[:,2]*data[:,3]).astype(float)/128
    residual=reference-np.floor(raws/128+0.5)
    return float(20*np.log10(np.linalg.norm(residual)/np.linalg.norm(reference)))

rank=sorted(slots,key=lambda s:(np.mean(weighted[s]**2)**.5+.2*abs(np.mean(weighted[s]))-.4*(freq[columns[s[0]][s[1]]]>1),s))
queue=[];seen=set()
def offer(seq):
    ds=tuple(sorted(set(seq)))
    if not ds or len(ds)>24 or ds in seen or time.monotonic()>=deadline:return
    seen.add(ds);actions=compensate(ds)
    mse,bias,std=error(ds,actions)
    savings=sum(2/freq[columns[c][p]] for c,p in ds)
    score=mse+.000015*len(actions)-.000006*savings-.000004*len(ds)
    queue.append((score,ds,actions,bias,std))

for n in (1,2,3,4,5,6,8,10,12,16,20,24):
    if time.monotonic()>=deadline:break
    for order in (rank,sorted(slots),sorted(slots,key=lambda s:(s[0],-s[1])),
                  sorted(slots,key=lambda s:(freq[columns[s[0]][s[1]]],s[0]))):offer(order[:n])
    for restart in range(3):
        if time.monotonic()>=deadline:break
        offer(rng.sample(slots,min(n,len(slots))))
queue.sort(key=lambda r:r[0]);beam=queue[:8]
for _,ds,_,_,_ in beam:
    if time.monotonic()>=deadline:break
    for s in rank[:8]:offer((*ds,s))
    for s in ds[:3]:offer([x for x in ds if x!=s])
for _ in range(25):
    if time.monotonic()>=deadline:break
    ds=set(rng.choice(beam)[1]);ds.discard(rng.choice(tuple(ds)));ds.add(rng.choice(slots));offer(ds)
queue.sort(key=lambda r:r[0]);selected=[];seen_selected=set()
for n in (1,2,3,4,5,6,8,10,12,16,20,24):
    for row in (r for r in queue if len(r[1])==n):
        if row[1] not in seen_selected:selected.append(row);seen_selected.add(row[1])
        if sum(len(q[1])==n for q in selected)>=3:break
for row in queue:
    if len(selected)>=80:break
    if row[1] not in seen_selected:selected.append(row);seen_selected.add(row[1])

for score,ds,actions,bias,std in selected:
    if time.monotonic()>=deadline or len(manifest['trials'])>=80 or deadline-time.monotonic()<12:break
    num=len(manifest['trials'])+1
    directory=EXP/f'trial_{num:03d}';directory.mkdir(exist_ok=True)
    path=directory/'candidate.py';path.write_text(source(ds,actions))
    record={'index':num,'source':str(path),'deletions':ds,'compensation':[
       {'column':col,'kind':features[i][0],'observation':features[i][1]} for i,col in actions],
       'proxy_score':score,'proxy_bias':bias,'proxy_std':std}
    try:
        sp=importlib.util.spec_from_file_location(f'trial_{num}',path)
        cm=importlib.util.module_from_spec(sp);sp.loader.exec_module(cm)
        circuit=cm.build_circuit();circuit.validate()
        record['gate_cost']=circuit.gatecost().total
        record['partial_product_count']=circuit.partial_product_count
        record['small_evm_db']=evm(circuit,small)
        if (record['small_evm_db']<-57.45 and
                (record['gate_cost']<parent_cost or record['partial_product_count']<parent_pp)
                and deadline-time.monotonic()>8):
            record['large_evm_db']=evm(circuit,large)
            if record['large_evm_db']<-57.58:manifest['finalists'].append(num)
    except Exception as exc:record['exception']=repr(exc)
    manifest['trials'].append(record)
    (EXP/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('trial',num,'size',len(ds),'cost',record.get('gate_cost'),
          'evm',record.get('small_evm_db'),record.get('large_evm_db'),flush=True)
manifest['search_elapsed_seconds']=time.monotonic()-start
(EXP/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print('SEARCH_COMPLETE',manifest['search_elapsed_seconds'],'finalists',manifest['finalists'],flush=True)
