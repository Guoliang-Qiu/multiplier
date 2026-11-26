"""Deterministic, time-bounded wide partial-product mutation search.

All stimuli come exclusively from the configured external workload.  Proxy arithmetic
prioritizes trials; actual circuit simulation and the official tools decide outcomes.
"""
import importlib.util
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np

START = time.monotonic()
DEADLINE = START + 30 * 60
ROOT = Path('/home/guoliang/multiplier')
EXP = ROOT / 'experiments/5/candidate_g0005_0000'
PARENT = EXP / 'parent.py'
STIM = ROOT / 'stimulus.npy'
sys.path.insert(0, '/home/guoliang/open_question_solver')
sys.path.insert(0, str(ROOT))
from tools.circuit_kit.circuit.multiplier.tap2_9bit_multiplier import OUT_TOTAL

spec = importlib.util.spec_from_file_location('frozen_wide_parent', PARENT)
parent = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parent)
source = PARENT.read_text()
assert source.count('        return all_columns\n') == 1
rng = random.Random(20260505)
work = np.load(STIM, mmap_mode='r')
small = np.asarray(work[::256], dtype=np.int64)
large = np.asarray(work[::32], dtype=np.int64)

class Snapshot(parent.Candidate):
    def _product_columns(self, a,b,c,d,zero,one):
        result = super()._product_columns(a,b,c,d,zero,one)
        self.snapshot = [col[:] for col in result]
        return result

snap = Snapshot()
snap.setup()
cols = snap._product_columns(*[snap.input_ids[i:i+9] for i in range(0,36,9)],snap._zero,snap._one)
slots = [(col,pos,node) for col,bucket in enumerate(cols[:11]) for pos,node in enumerate(bucket)]
# Boolean vector interpreter on the original pre-compression semantic network.
def semantic_values(circ, samples):
    n = len(samples)
    values = [None] * len(circ.nodes)
    for bus in range(4):
        for bit in range(9):
            values[circ.input_ids[9*bus+bit]] = ((samples[:,bus] >> bit)&1).astype(np.int32)
    for idx,node in enumerate(circ.nodes):
        if values[idx] is not None: continue
        kind=node.kind
        if kind=='ZERO': out=np.zeros(n,dtype=np.int32)
        elif kind=='ONE': out=np.ones(n,dtype=np.int32)
        elif kind=='NOT': out=1-values[node.inputs[0]]
        elif kind=='AND': out=values[node.inputs[0]]&values[node.inputs[1]]
        elif kind=='OR': out=values[node.inputs[0]]|values[node.inputs[1]]
        elif kind=='XOR': out=values[node.inputs[0]]^values[node.inputs[1]]
        elif kind=='MUX_XOR':
            a,b,c,d,e=(values[i] for i in node.inputs)
            out=e^((a&b)|(c&d))
        else: raise ValueError(kind)
        values[idx]=out
    return values

v=semantic_values(snap, small)
slotvals={ (c,p):v[node] for c,p,node in slots }
# Inputs and retained semantic slot signals are possible compact observation features.
features=[]
for j,node in enumerate(snap.input_ids): features.append((f'input:{j}',node,v[node]))
for c,p,node in slots:
    if node not in (snap._zero,snap._one) and c>=5:
        features.append((f'slot:{c}:{p}',node,v[node]))
seen=set();features=[f for f in features if not (f[1] in seen or seen.add(f[1]))]
# Empirical residual in raw integer units includes all parent's structural approximations.
base=snap._build_circuit().simulate_many(small.tolist())
base=np.asarray(base,dtype=np.int64)
exact=small[:,0]*small[:,1]+small[:,2]*small[:,3]
ref=exact/128.0
norm=np.mean(ref**2)

def evm(raw,reference=ref,denom=norm):
    err=reference-np.floor(raw/128.0+0.5)
    return 10*np.log10(np.mean(err*err)/denom)

# Low-column groups, same semantic gate repeated, bias ranking, sparse weighted sets.
weights={key:(1<<key[0])*val.astype(np.int64) for key,val in slotvals.items()}
keys=[(c,p) for c,p,node in slots if c>=3 and node not in (snap._zero,snap._one)]
ranked=sorted(keys,key=lambda k:(k[0],np.mean(weights[k])))
by_node={}
for c,p,node in slots:
    if (c,p) in keys:by_node.setdefault(node,[]).append((c,p))
node_groups=[x for x in by_node.values() if len(x)>1]

manifest={'seed':20260505,'budget_seconds':1800,'start_monotonic':START,
          'parent':{'cost':1067.2,'evm_db':-58.34955620145295,'slots':101,
                    'columns':[[{'position':p,'node':int(n),'kind':snap.nodes[n].kind} for p,n in enumerate(bucket)] for bucket in cols]},
          'trials':[],'finalists':[]}
archive=json.loads((ROOT/'generations/pareto_archive/archive.json').read_text())
pop=[x['objectives'] for x in archive['records']]
# Also compare current generation candidates' complete verified archive records if present.
def nondominated(obj):
    return not any(all(x<=y+1e-8 for x,y in zip(other,obj)) and any(x<y-1e-8 for x,y in zip(other,obj)) for other in pop)

def emit(deletions, additions, target):
    # Positions always refer to ORIGINAL pre-compression columns and are removed backwards.
    inserted='''        # Wide mutation: delete original slots in reverse position order; all
        # compensation remains explicit weighted pre-compression bits.
        for col, pos in %r:
            all_columns[col].pop(pos)
        for col, feature, gate, second in %r:
            if feature < 0:
                bit = one
            else:
                nodes = [a,b,c,d]
                x = nodes[feature//9][feature%%9]
                if gate == 'not': bit = self._not(x)
                elif gate == 'and': bit = self._and(x, nodes[second//9][second%%9])
                elif gate == 'or': bit = self._or(x, nodes[second//9][second%%9])
                elif gate == 'xor': bit = self._xor(x, nodes[second//9][second%%9])
                else: bit = x
            all_columns[col].append(bit)
''' % (tuple(sorted(deletions,reverse=True)),tuple(additions))
    target.write_text(source.replace('        return all_columns\n',inserted+'        return all_columns\n'))

def run_tool(script,path,timeout):
    result=subprocess.run([sys.executable,str(ROOT/script),str(path)]+(['--stimulus-file',str(STIM)] if script=='eval.py' else []),capture_output=True,text=True,timeout=timeout,cwd=ROOT)
    if result.returncode: raise RuntimeError(f'{script}: {result.stderr}')
    return json.loads(result.stdout)

# Aim at small accurate configurations first, then progressively expand.
tried=set(); best=None; count=0
sizes=[1,2,3,4,5,6,8,10,12,15,18,21,24]
for size in sizes:
    if time.monotonic() >= DEADLINE-65 or count>=80:break
    pool=[]
    for rep in range(140):
        if time.monotonic() >= DEADLINE-65:break
        mode=rep%7
        if mode==0:
            offset=rng.randrange(max(1,len(ranked)-size+1)); ds=ranked[offset:offset+size]
        elif mode==1:
            center=rng.randrange(3,11); ds=sorted(keys,key=lambda k:(abs(k[0]-center),rng.random()))[:size]
        elif mode==2:
            ds=sorted(keys,key=lambda k:(abs(np.mean(weights[k]))/(1+np.std(weights[k])),rng.random()))[:size]
        elif mode==3:
            group=rng.choice(node_groups) if node_groups else []
            ds=list(dict.fromkeys(group+sorted(keys,key=lambda k:rng.random())[:size]))[:size]
        elif mode==4:
            ds=rng.sample(keys,min(size,len(keys)))
        elif mode==5:
            ds=sorted(keys,key=lambda k:(k[0],rng.random()))[:size]
        else:
            ds=sorted(keys,key=lambda k:(-k[0],rng.random()))[:size]
        ds=tuple(sorted(set(ds)))
        if len(ds)!=size or ds in tried:continue
        delta=sum((weights[k] for k in ds),np.zeros(len(small),dtype=np.int64))
        predicted=base-delta
        # Coordinate descent over constant bits, and conditional single-input / shared predicates.
        compensation=[]; gain=evm(predicted)
        for step in range(min(8,max(1,size//2))):
            if time.monotonic()>=DEADLINE-65:break
            choices=[]
            for col in range(5,14):
                choices.append((col,-1,'one',0,np.ones(len(small),dtype=np.int32)))
                for feat in rng.sample(features,min(12,len(features))):
                    busbit=snap.input_ids.index(feat[1]) if feat[1] in snap.input_ids else None
                    if busbit is not None:
                        choices.append((col,busbit,'wire',0,feat[2]))
                        choices.append((col,busbit,'not',0,1-feat[2]))
            for col,feature,gate,second,bit in choices:
                if time.monotonic()>=DEADLINE-65: break
                if (col,feature,gate,second) in compensation:continue
                score=evm(predicted+(bit.astype(np.int64)<<col)) + .0006*(step+1)
                if score<gain-.0008:
                    gain=score; winner=(col,feature,gate,second,bit)
            if not any('winner' in locals() for _ in [0]):break
            col,feature,gate,second,bit=winner
            compensation.append((col,feature,gate,second));predicted=predicted+(bit.astype(np.int64)<<col)
            del winner
        proxy=evm(predicted)+.002*len(compensation)-.0004*size
        pool.append((proxy,ds,compensation))
    # Beam-like shortlist: preserve diversity and favor improvement over parent proxy.
    for proxy,ds,comp in sorted(pool,key=lambda item:item[0])[:min(8,max(2,80-count))]:
        if time.monotonic()>=DEADLINE-65 or count>=80:break
        if ds in tried:continue
        tried.add(ds); count+=1
        trial=EXP/'trials'/f'trial_{count:03d}'
        trial.mkdir(parents=True,exist_ok=True)
        path=trial/'candidate.py'; emit(ds,comp,path)
        record={'index':count,'deletions':ds,'compensation':comp,'proxy_evm_db':proxy,'size':size}
        try:
            costs=run_tool('gate_cost.py',path,min(20,max(2,DEADLINE-time.monotonic()-60)))
            record.update(costs)
            if costs['partial_product_count'] != 101-len(ds)+len(comp): raise AssertionError('dishonest slot count')
            if costs['gate_cost']>=1067.2 and costs['partial_product_count']>=101:continue
            module_spec=importlib.util.spec_from_file_location(f'trial_{count}',path)
            module=importlib.util.module_from_spec(module_spec);module_spec.loader.exec_module(module)
            circuit=module.build_circuit()
            rs=np.asarray(circuit.simulate_many(small.tolist()),dtype=np.int64)
            record['screen_evm_db']=evm(rs)
            if record['screen_evm_db']>-57.49:continue
            rl=np.asarray(circuit.simulate_many(large.tolist()),dtype=np.int64)
            el=(large[:,0]*large[:,1]+large[:,2]*large[:,3])/128.0
            record['validation_evm_db']=evm(rl,el,np.mean(el**2))
            if record['validation_evm_db']>-57.52:continue
            if not nondominated((costs['gate_cost'],record['validation_evm_db'],costs['partial_product_count'])):continue
            # Full official metrics only for finalists; budget protects full evaluation.
            if time.monotonic()+48>=DEADLINE:continue
            performance=run_tool('eval.py',path,min(55,max(2,DEADLINE-time.monotonic()-5)))
            record['complete_metrics']=performance
            obj=(costs['gate_cost'],performance['evm_db'],costs['partial_product_count'])
            if performance['evm_db'] < -57.6 and nondominated(obj):
                manifest['finalists'].append(record)
                if best is None or (obj[0]<best[0][0] or (obj[0]==best[0][0] and obj[1]<best[0][1])):
                    best=(obj,str(path),record)
        except Exception as e:
            record['failure']=repr(e)
        finally:
            manifest['trials'].append(record)
            (trial/'metrics.json').write_text(json.dumps(record,indent=2,default=int)+'\n')
            (EXP/'search_manifest.json').write_text(json.dumps(manifest,indent=2,default=int)+'\n')
    print('size',size,'trials',count,'best',best[0] if best else None,'remaining',round(DEADLINE-time.monotonic()),flush=True)

manifest['search_end_monotonic']=time.monotonic()
manifest['trial_count']=count
manifest['chosen']=best[2] if best else None
(EXP/'search_manifest.json').write_text(json.dumps(manifest,indent=2,default=int)+'\n')
print('SEARCH_COMPLETE', count,'best',best[0] if best else None,flush=True)
