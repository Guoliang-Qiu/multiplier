"""Timed deterministic partial-product deletion search on the fixed workload."""
import importlib.util
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
import numpy as np

start = time.monotonic()
deadline = start + 30*60
seed = 18473
rng = random.Random(seed)
root = Path('/home/guoliang/multiplier')
exp = root/'experiments/2/candidate_g0002_0004'
parent_path = exp/'parent.py'
source = parent_path.read_text()
data = np.load(root/'stimulus.npy', mmap_mode='r')
screen = np.asarray(data[::128])
archive = json.loads((root/'generations/pareto_archive/archive.json').read_text())['records']
objectives = [r['objectives'] for r in archive]
spec = importlib.util.spec_from_file_location('frozen_parent', parent_path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
pre = mod.Candidate()
a,b,c,d,z,o = pre.setup()
columns = pre._product_columns(a,b,c,d,z,o)
slots = {(col,pos):node for col in range(4,11) for pos,node in enumerate(columns[col]) if node not in (z,o)}
print('START',start,'DEADLINE',deadline,'COLS',[len(c) for c in columns],flush=True)

def run(circuit, rows, observations=()):
    n=len(rows); v=[None]*len(circuit.nodes)
    v[circuit._zero]=np.zeros(n,dtype=bool)
    v[circuit._one]=np.ones(n,dtype=bool)
    for bus in range(4):
        for bit,node in enumerate(circuit.input_ids[bus*9:(bus+1)*9]):
            v[node]=((rows[:,bus]>>bit)&1).astype(bool)
    for i,node in enumerate(circuit.nodes):
        if v[i] is not None:continue
        t=[v[j] for j in node.inputs]
        if node.kind=='AND':v[i]=t[0]&t[1]
        elif node.kind=='OR':v[i]=t[0]|t[1]
        elif node.kind=='XOR':v[i]=t[0]^t[1]
        elif node.kind=='NOT':v[i]=~t[0]
        elif node.kind=='MUX_XOR':v[i]=t[4]^((t[0]&t[1])|(t[2]&t[3]))
        else:raise ValueError(node.kind)
    if not circuit.output_ids:return None,{i:v[i] for i in observations}
    raw=np.zeros(n,dtype=np.int64)
    for bit,node in enumerate(circuit.output_ids):raw+=v[node].astype(np.int64)<<bit
    raw-=((raw>>18)&1)<<19
    return raw,{i:v[i] for i in observations}

nodes=list(dict.fromkeys(slots.values()))
_,obs=run(pre,screen,nodes+pre.input_ids)
pre._columns=[list(col) for col in columns]
pre.partial_product_count=sum(map(len,columns))
pre._compress_columns();pre._build_outputs()
base,_=run(pre,screen)
ref=(screen[:,0]*screen[:,1]+screen[:,2]*screen[:,3])/128.
base_loss=float(np.mean((ref-np.floor(base/128+.5))**2))
impact={key:(1<<key[0])*obs[node].astype(np.int32) for key,node in slots.items()}

def proxy(keys):
    delta=np.sum([impact[k] for k in keys],axis=0,dtype=np.int32)
    e=ref-np.floor((base-delta)/128+.5)
    return float(np.mean(e*e)-.00008*len(keys)+.000001*abs(np.mean(delta)))

pool=[];seen=set()
def add(keys):
    keys=tuple(sorted(set(keys)))
    if 1<=len(keys)<=24 and keys not in seen:seen.add(keys);pool.append(keys)
for col in range(4,11):
    seq=[k for k in slots if k[0]==col]
    for width in (2,4,6,8,12,16,24):add(seq[:width]);add(seq[-width:])
rank=sorted(slots,key=lambda k:(np.mean(impact[k]),k))
for width in (2,4,6,8,12,16,20,24):add(rank[:width]);add(rank[-width:])
for n in nodes:add([k for k,v in slots.items() if v==n])
for _ in range(100):
    if time.monotonic()>=deadline:break
    add(rng.sample(list(slots),min(rng.choice((3,5,8,12,16,20,24)),len(slots))))
for state in pool[:35]:
    if time.monotonic()>=deadline:break
    for _ in range(5):
        if time.monotonic()>=deadline or len(state)>=24:break
        choices=rng.sample([k for k in slots if k not in state],min(12,len(slots)-len(state)))
        if not choices:break
        state=tuple(sorted(state+(min(choices,key=lambda k:proxy(state+(k,))),)))
        add(state)
for state in pool[-80:]:
    if time.monotonic()>=deadline:break
    if len(state)>3:add(min((tuple(k for k in state if k!=drop) for drop in state),key=proxy))
beam=sorted(pool,key=proxy)[:8]
for _ in range(3):
    if time.monotonic()>=deadline:break
    new=[]
    for state in beam:
        if time.monotonic()>=deadline:break
        for k in rng.sample(list(slots),min(10,len(slots))):
            v=set(state)
            if k in v:v.remove(k)
            else:v.add(k)
            if v:add(v);new.append(tuple(sorted(v)))
    beam=sorted(new,key=proxy)[:8]

def compensation(keys):
    delta=np.sum([impact[k] for k in keys],axis=0,dtype=np.int32)
    current=base-delta
    retained=[n for n in nodes+pre.input_ids if n not in {slots[k] for k in keys}]
    retained=list(dict.fromkeys(retained))[:32]
    predicates=[('self._one',np.ones(len(screen),dtype=bool))]+[(str(i),obs[i]) for i in retained]
    actions=[]
    for _ in range(4):
        if time.monotonic()>=deadline:break
        choices=[]
        for col in range(4,11):
            for expr,p in predicates:
                for op in ('direct','and','or','xor') if actions else ('direct',):
                    if op=='direct':q=p;word=expr;penalty=0
                    else:
                        previous=actions[-1]
                        if op=='and':q=previous[2]&p
                        elif op=='or':q=previous[2]|p
                        else:q=previous[2]^p
                        word=f'self._{op}({previous[1]}, {expr})';penalty=.00008
                    trial=current+(1<<col)*q
                    loss=float(np.mean((ref-np.floor(trial/128+.5))**2)+penalty+.00003)
                    choices.append((loss,col,word,q))
        candidate=min(choices,key=lambda x:x[0])
        if candidate[0]>=float(np.mean((ref-np.floor(current/128+.5))**2)):break
        _,col,expr,q=candidate
        actions.append((col,expr,q));current+=(1<<col)*q
    return [(col,expr) for col,expr,_ in actions]

def emit(keys,bits):
    lines=['        # Delete frozen original slots in descending position order.']
    for col in sorted({c for c,p in keys}):
        for pos in sorted((p for c,p in keys if c==col),reverse=True):lines.append(f'        del columns[{col}][{pos}]')
    for col,expr in bits:lines.append(f'        columns[{col}].append({expr})')
    anchor='        return columns\n\ndef build_circuit():'
    assert source.count(anchor)==1
    return source.replace(anchor,'\n'.join(lines)+'\n        return columns\n\ndef build_circuit():')

manifest={'seed':seed,'start_monotonic':start,'deadline_monotonic':deadline,'parent':{'gate_cost':963.2,'evm_db':-57.61668813404249,'partial_product_count':90},'original_column_lengths':[len(c) for c in columns],'archive_objectives':objectives,'screen_stride':128,'validation_stride':32,'trials':[]}
ordered=[]
for width in (2,3,4,5,6,8,10,12,16,20,24):ordered+=sorted((k for k in pool if len(k)==width),key=proxy)[:5]
ordered=list(dict.fromkeys(ordered+sorted(pool,key=proxy)))
chosen=None
trial_root=exp/'trials';trial_root.mkdir(exist_ok=True)
for keys in ordered:
    if len(manifest['trials'])>=80 or time.monotonic()+12>=deadline:break
    bits=compensation(keys)
    index=len(manifest['trials']);folder=trial_root/f'{index:03d}';folder.mkdir(exist_ok=True)
    path=folder/'candidate.py';path.write_text(emit(keys,bits))
    spec=importlib.util.spec_from_file_location(f'wide_trial_{index}',path)
    candidate=importlib.util.module_from_spec(spec);spec.loader.exec_module(candidate)
    record={'index':index,'deletions':keys,'compensation':bits,'proxy':proxy(keys)}
    try:
        circuit=candidate.build_circuit();circuit.validate()
        cost=circuit.gatecost().total;pp=circuit.partial_product_count
        raw,_=run(circuit,screen)
        loss=float(np.mean((ref-np.floor(raw/128+.5))**2))
        record.update(gate_cost=cost,partial_product_count=pp,screen_mse=loss,status='screen_rejected')
        if loss<base_loss*1.8 and (cost<963.2 or pp<90):
            larger=np.asarray(data[::32]);vr=(larger[:,0]*larger[:,1]+larger[:,2]*larger[:,3])/128.
            result,_=run(circuit,larger)
            vl=float(np.mean((vr-np.floor(result/128+.5))**2))
            record.update(validation_mse=vl,status='validation_rejected')
            if vl<base_loss*1.45 and (chosen is None or (cost,vl,pp)<(chosen['gate_cost'],chosen['validation_mse'],chosen['partial_product_count'])):
                chosen=record;record['status']='reserved_finalist'
    except Exception as exc:record.update(status='invalid',error=repr(exc))
    manifest['trials'].append(record)
    if index%5==0:print('TRIAL',index,record,'ELAPSED',time.monotonic()-start,flush=True)
    (exp/'search_manifest.json').write_text(json.dumps(manifest,indent=2))
manifest['elapsed_search_seconds']=time.monotonic()-start
manifest['selected_trial']=chosen['index'] if chosen else None
print('SEARCH COMPLETE',len(manifest['trials']),'SELECTED',manifest['selected_trial'],flush=True)
verified=parent_path
if chosen:
    path=trial_root/f"{chosen['index']:03d}"/'candidate.py'
    gate=json.loads(subprocess.check_output([sys.executable,str(root/'gate_cost.py'),str(path)],text=True))
    ev=json.loads(subprocess.check_output([sys.executable,str(root/'eval.py'),str(path),'--stimulus-file',str(root/'stimulus.npy')],text=True))
    vec=[gate['gate_cost'],ev['evm_db'],gate['partial_product_count']]
    nondominated=not any(all(x<=y+1e-9 for x,y in zip(v,vec)) for v in objectives)
    chosen['complete_verification']={'gate':gate,'eval':ev,'archive_nondominated':nondominated}
    if ev['evm_db'] < -57.6 and nondominated:verified=path
if verified==parent_path:
    gate=json.loads(subprocess.check_output([sys.executable,str(root/'gate_cost.py'),str(parent_path)],text=True))
    ev=json.loads(subprocess.check_output([sys.executable,str(root/'eval.py'),str(parent_path),'--stimulus-file',str(root/'stimulus.npy')],text=True))
    manifest['fallback_verification']={'gate':gate,'eval':ev}
target=root/'generations/2/candidate_g0002_0004.py'
shutil.copyfile(verified,target)
manifest['delivered_source']=str(verified)
manifest['delivered_metrics']=chosen['complete_verification'] if verified!=parent_path else manifest['fallback_verification']
manifest['finished_monotonic']=time.monotonic()
(exp/'search_manifest.json').write_text(json.dumps(manifest,indent=2))
(exp/'partial_product.complete').write_text('complete\n')
print('DELIVERED',verified,manifest['delivered_metrics'],flush=True)
