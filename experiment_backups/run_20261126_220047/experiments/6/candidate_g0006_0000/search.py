"""Bounded deterministic search of original precompression slot deletions."""
import importlib.util
import json
import random
import sys
import time
from pathlib import Path
import numpy as np

ROOT=Path('/home/guoliang/multiplier')
HERE=ROOT/'experiments/6/candidate_g0006_0000'
sys.path.insert(0,'/home/guoliang/open_question_solver')
start=time.monotonic(); deadline=start+30*60
seed=6000; rng=random.Random(seed)
original=(HERE/'parent.py').read_text()
data=np.load(ROOT/'stimulus.npy',mmap_mode='r')
broad=np.asarray(data[::256]); validation=np.asarray(data[::32])

def load(path):
    spec=importlib.util.spec_from_file_location('wide_'+path.parent.name,path)
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module.Candidate()

parent=load(HERE/'parent.py')
a,b,c,d,zero,one=parent.setup()
columns=parent._product_columns(a,b,c,d,zero,one)
slots=[(k,p,n) for k in range(2,11) for p,n in enumerate(columns[k])]
(HERE/'columns.json').write_text(json.dumps({str(k):v for k,v in enumerate(columns)},indent=2))
print('START',start,deadline,sum(map(len,columns)),flush=True)

def signals(samples):
    buses=[samples[:,k]&511 for k in range(4)]
    cursors=[0]*4; values=[]
    for node in parent.nodes:
        k=node.kind
        if k=='ZERO': v=np.zeros(len(samples),dtype=np.uint8)
        elif k=='ONE': v=np.ones(len(samples),dtype=np.uint8)
        elif k.startswith('IN_'):
            bus='ABCD'.index(k[-1]); v=((buses[bus]>>cursors[bus])&1).astype(np.uint8); cursors[bus]+=1
        else:
            x=[values[i] for i in node.inputs]
            if k=='NOT': v=1-x[0]
            elif k=='AND': v=x[0]&x[1]
            elif k=='OR': v=x[0]|x[1]
            elif k=='XOR': v=x[0]^x[1]
            elif k=='MUX_XOR': v=x[4]^((x[0]&x[1])|(x[2]&x[3]))
            else: raise ValueError(k)
        values.append(v)
    return values

original_input_ids=list(parent.input_ids)
sv=signals(broad)
base_raw=np.asarray(load(HERE/'parent.py')._build_circuit().simulate_many(broad.tolist()),dtype=np.int64)
ref=broad[:,0]*broad[:,1]+broad[:,2]*broad[:,3]
weighted={(k,p):sv[n].astype(np.int32)*(1<<k) for k,p,n in slots}
frequency={}
for k,p,n in slots: frequency[n]=frequency.get(n,0)+1
rank=sorted(slots,key=lambda t:(t[0],-frequency[t[2]],t[1]))
low=[t[:2] for t in rank if t[0]<=6]; pairs=[t[:2] for t in rank]

def compensate(deletions):
    lost=sum((weighted[p] for p in deletions),np.zeros(len(broad),dtype=np.int32))
    wanted=lost+ref-base_raw
    retained=[n for k,p,n in slots if (k,p) not in deletions and k<=8 and n not in (zero,one)]
    ids=list(dict.fromkeys(retained+original_input_ids))
    ids.sort(key=lambda n:-abs(float(np.dot(sv[n].astype(float)-.5,wanted.astype(float)))))
    ids=ids[:16]
    choices=[('node',n,sv[n]) for n in ids]+[('not',n,1-sv[n]) for n in ids[:8]]+[('one',one,sv[one])]
    for i in range(min(4,len(ids))):
        for j in range(i+1,min(4,len(ids))):
            n,m=ids[i],ids[j]
            choices.extend([('and',(n,m),sv[n]&sv[m]),('or',(n,m),sv[n]|sv[m]),('xor',(n,m),sv[n]^sv[m])])
    selected=[]; adjustment=np.zeros(len(broad),dtype=np.int32)
    choices=[(kind,key,sig.astype(np.int32)) for kind,key,sig in choices]
    for step in range(min(8,max(2,len(deletions)//2+1))):
        if time.monotonic()>=deadline: break
        e=np.floor((base_raw-lost+adjustment)/128+.5)-ref/128
        before=float(np.mean(e*e)); best=None
        for col in range(2,11):
            for kind,key,sig in choices:
                error=np.floor((base_raw-lost+adjustment+(1<<col)*sig)/128+.5)-ref/128
                mse=float(np.mean(error*error))
                score=mse+0.0000005*(kind in ('and','or','xor'))
                if best is None or score<best[0]: best=(score,mse,col,kind,key,sig)
        if best is None or best[1]>=before-0.0000002: break
        _,_,col,kind,key,sig=best
        selected.append((col,kind,key)); adjustment+=(1<<col)*sig
    error=np.floor((base_raw-lost+adjustment)/128+.5)-ref/128
    mse=float(np.mean(error*error))
    return selected,mse+.000002*len(selected)-.000003*len(deletions),mse

def emit(deletions,actions):
    lines=[]; grouped={}
    for col,pos in deletions: grouped.setdefault(col,[]).append(pos)
    for col in sorted(grouped):
        for pos in sorted(grouped[col],reverse=True): lines.append(f'        del columns[{col}][{pos}]')
    for col,kind,key in actions:
        if kind=='one': expression='one'
        elif kind=='node': expression=str(key)
        elif kind=='not': expression=f'self._not({key})'
        else: expression=f'self._{kind}({key[0]}, {key[1]})'
        lines.append(f'        columns[{col}].append({expression})')
    anchor='        columns[4].append(g_1)\n        return columns'
    assert original.count(anchor)==1
    return original.replace(anchor,'        columns[4].append(g_1)\n'+'\n'.join(lines)+'\n        return columns')

manifest={'seed':seed,'start_monotonic':start,'deadline_monotonic':deadline,'parent':{'gate_cost':1057,'evm_db':-58.291617784559755,'partial_product_count':100},'trials':[],'best':None}
seen=set(); best=None

def trial(deletions,tag):
    global best
    ds=tuple(sorted(set(deletions)))
    if not ds or len(ds)>24 or ds in seen or time.monotonic()+100>=deadline or len(manifest['trials'])>=80: return
    seen.add(ds); actions,proxy,mse=compensate(ds)
    if time.monotonic()+100>=deadline: return
    index=len(manifest['trials']); folder=HERE/f'trial_{index:03d}'; folder.mkdir(exist_ok=True)
    path=folder/'candidate.py'; path.write_text(emit(ds,actions))
    record={'trial':index,'source':str(path),'tag':tag,'deletion_slots':ds,'observations':actions,'compensation_bits':len(actions),'seed':seed,'budget_seconds':1800,'proxy':proxy,'proxy_mse':mse,'elapsed_seconds':time.monotonic()-start}
    try:
        circuit=load(path)._build_circuit(); circuit.validate()
        cost=circuit.gatecost().total
        record.update(gate_cost=cost,partial_product_count=circuit.partial_product_count)
        if cost<1057:
            out=np.asarray(circuit.simulate_many(broad.tolist()))
            err=np.floor(out/128+.5)-ref/128
            record['broad_evm_db']=float(20*np.log10(np.linalg.norm(err)/np.linalg.norm(ref/128)))
            if record['broad_evm_db']< -57.68 and time.monotonic()+90<deadline:
                out2=np.asarray(circuit.simulate_many(validation.tolist()))
                ref2=validation[:,0]*validation[:,1]+validation[:,2]*validation[:,3]
                e2=np.floor(out2/128+.5)-ref2/128
                record['validation_evm_db']=float(20*np.log10(np.linalg.norm(e2)/np.linalg.norm(ref2/128)))
                if record['validation_evm_db']< -57.68:
                    if best is None or (cost,record['validation_evm_db'],circuit.partial_product_count)<(best['gate_cost'],best['validation_evm_db'],best['partial_product_count']):
                        best=record; manifest['best']=index
    except Exception as exc: record['error']=repr(exc)
    manifest['trials'].append(record)
    (folder/'metrics.json').write_text(json.dumps(record,indent=2))
    (HERE/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print('TRIAL',index,len(ds),len(actions),record.get('gate_cost'),record.get('broad_evm_db'),record.get('validation_evm_db'),flush=True)

for width in range(1,25):
    if time.monotonic()+110>=deadline or len(manifest['trials'])>=80: break
    proposals=[]
    for offset in range(min(4,len(low))): proposals.append((low[offset:offset+width],'contiguous'))
    proposals.append((low[:width],'greedy'))
    proposals.append((pairs[::max(1,len(pairs)//width)][:width],'sparse'))
    repeat=sorted(slots,key=lambda t:(-frequency[t[2]],t[0],t[1]))
    proposals.append(([t[:2] for t in repeat[:width]],'repeated'))
    for restart in range(3):
        pool=low[:min(len(low),max(12,3*width))]
        if len(pool)>=width: proposals.append((rng.sample(pool,width),'random_restart'))
    scored=[]
    for ds,tag in proposals:
        if time.monotonic()>=deadline: break
        if len(ds)==width:
            _,proxy,_=compensate(set(ds)); scored.append((proxy,tuple(sorted(ds)),tag))
    for _,ds,tag in sorted(scored)[:3]:
        if time.monotonic()+100>=deadline: break
        trial(ds,tag)
    if width>=5 and scored and time.monotonic()+100<deadline:
        ds=set(min(scored)[1]); backward=[]
        for p in ds:
            if time.monotonic()>=deadline: break
            _,proxy,_=compensate(ds-{p}); backward.append((proxy,p))
        if backward: trial(ds-{min(backward)[1]},'backward_beam')
manifest['search_elapsed_seconds']=time.monotonic()-start
manifest['trial_count']=len(manifest['trials'])
(HERE/'manifest.json').write_text(json.dumps(manifest,indent=2))
print('STOP',manifest['search_elapsed_seconds'],manifest['trial_count'],manifest['best'],flush=True)
