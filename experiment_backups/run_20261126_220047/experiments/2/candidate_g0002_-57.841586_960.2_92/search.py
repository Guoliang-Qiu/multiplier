"""Deterministic wide-column search; all samples come from fixed external stimulus.

Search is deliberately local to pre-compression slots. Complete metrics remain
authoritative; a weighted linear estimate is only a ranking heuristic.
"""
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import numpy as np

start = time.monotonic()
deadline = start + 30 * 60
ROOT = Path('/home/guoliang/multiplier')
HERE = ROOT / 'experiments/2/candidate_g0002_0000'
PARENT = HERE / 'parent.py'
TRIALS = HERE / 'trials'
TRIALS.mkdir(exist_ok=True)
sys.path.insert(0, '/home/guoliang/open_question_solver')
sys.path.insert(0, str(ROOT))
import eval as evaluator
from tools.circuit_kit.circuit.simulation import _simulate_packed_values

source = PARENT.read_text()
needle = source[source.index('    def _product_columns(self, a, b, c, d, zero, one):'):source.index('\ndef build_circuit():')]
assert 'del columns[4][1]' in needle
rng = random.Random(20260223)
data = np.load(ROOT / 'stimulus.npy', allow_pickle=False)
small = data[np.arange(0, len(data), max(1, len(data)//4096))[:4096]]
large = data[np.arange(0, len(data), max(1, len(data)//32768))[:32768]]

spec = importlib.util.spec_from_file_location('frozen_parent', PARENT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
probe = module.Candidate()
a,b,c,d,z,o = probe.setup()
original = probe._product_columns_before_compensation(a,b,c,d,z,o)
slots = [(col,pos) for col in range(4,11) for pos in range(len(original[col])) if (col,pos)!=(4,1)]
print('start',start,'deadline',deadline,'original column sizes',list(map(len,original)),'slots',len(slots),flush=True)
# Linear signed contributions to the numeric raw product. Packed node evaluations
# are observations, not a claim of Boolean don't-care or circuit equivalence.
feature_samples = small[:1024].tolist()
slot_values = {s:np.empty(len(feature_samples),dtype=np.float64) for s in slots}
for st in range(0,len(feature_samples),64):
    chunk = feature_samples[st:st+64]
    values = _simulate_packed_values(probe,chunk,input_width=9)
    for s in slots:
        packed = values[original[s[0]][s[1]]]
        slot_values[s][st:st+len(chunk)] = [(packed >> j)&1 for j in range(len(chunk))]
parent_circuit=module.build_circuit()
parent_raw=np.asarray(parent_circuit.simulate_many(feature_samples),dtype=np.float64)
ref=(small[:1024,0].astype(np.float64)*small[:1024,1]+small[:1024,2]*small[:1024,3])/128
parent_e=ref-np.floor(parent_raw/128+0.5)
weight={s:slot_values[s]*(2.0**s[0]) for s in slots}
# Deterministic low-column, variance, bias and same-node ordering.
rank=sorted(slots,key=lambda s:(s[0], np.mean(weight[s]**2),s[1]))
node_groups={}
for s in slots: node_groups.setdefault(original[s[0]][s[1]],[]).append(s)
seeds=[]
for n in range(1,25):
    seeds.extend([tuple(rank[:n]),tuple(sorted(slots,key=lambda s:(s[0],-s[1]))[:n])])
for col in range(4,11):
    ss=[s for s in slots if s[0] in (col,col+1)]
    for n in (2,4,8,12,16,24): seeds.append(tuple(ss[:n]))
for group in node_groups.values():
    if len(group)>1: seeds.append(tuple(group))
for _ in range(160):
    n=rng.choice([2,3,4,5,6,8,10,12,16,20,24])
    seeds.append(tuple(rng.sample(slots,min(n,len(slots)))))

def proxy(ds):
    residual=sum((weight[s] for s in ds),np.zeros(len(ref)))
    # Predict output-rounding boundary crossings as well as mean/variance.
    error=ref-np.floor((parent_raw-residual)/128+0.5)
    bias=np.mean(residual)
    variance=np.var(residual)
    cone=sum((1.0 if len(node_groups[original[s[0]][s[1]]])==1 else .35) for s in ds)
    return float(np.mean(error*error)+.000025*variance+.00002*bias*bias-.00035*cone-.00004*len(ds))

# Greedy expansion and backward deletion, beam selection, seeded hill climbing.
if time.monotonic()<deadline-80:
    beam=[()]
    for depth in range(1,25):
        if time.monotonic()>=deadline-80: break
        pool=set()
        for subset in beam:
            for s in slots:
                if s not in subset: pool.add(tuple(sorted((*subset,s))))
        ranked=sorted(pool,key=lambda ds:(proxy(ds),ds))
        beam=ranked[:5]
        seeds+=beam[:2]
        if depth>=5:
            for ds in beam[:1]:
                for s in ds: seeds.append(tuple(x for x in ds if x!=s))
    for _ in range(15):
        if time.monotonic()>=deadline-80: break
        ds=set(rng.choice(seeds)); score=proxy(ds)
        for __ in range(35):
            if time.monotonic()>=deadline-80: break
            trial=set(ds)
            if trial and rng.random()<.5: trial.remove(rng.choice(tuple(sorted(trial))))
            else: trial.add(rng.choice(slots))
            if not trial or len(trial)>24:continue
            p=proxy(trial)
            if p<score:ds,score=trial,p
        seeds.append(tuple(ds))

unique={tuple(sorted(set(ds))) for ds in seeds if ds and len(set(ds))<=24}
# Include diverse wider deletions even if local approximation proxy disfavors them.
ordered=sorted(unique,key=lambda ds:(proxy(ds),len(ds),ds))
buckets={}
for ds in ordered:
    band=min(4,(len(ds)-1)//5)
    buckets.setdefault(band,[]).append(ds)
chosen=[]
for band, quota in enumerate([22,18,14,12,8]):
    chosen.extend(buckets.get(band,[])[:quota])
chosen=list(dict.fromkeys(chosen))[:74]
# Parent compensation retained exactly; proposed additional compensation consists
# of <= 2 explicit weighted bits, chosen using conditional signed residual.
obs=[s for s in slots if s[0]<=8]
obs=sorted(obs,key=lambda s:(s[0],s[1]))

def render(ds, actions):
    body=['    def _product_columns(self, a, b, c, d, zero, one):',
          '        """Delete original weighted slots; compensate locally before compression."""',
          '        columns = self._product_columns_before_compensation(a, b, c, d, zero, one)',
          '        original = tuple(tuple(bucket) for bucket in columns)']
    deletions=set(ds)|{(4,1)}
    for col,pos in sorted(deletions,reverse=True): body.append(f'        del columns[{col}][{pos}]')
    body.extend(['        # Frozen parent compensation, including its preexisting buffer.',
                 "        base = self._gate('OR', 119, 110)",
                 "        columns[4].append(self.add('OR', base, zero))"])
    for col,kind,s1,s2 in actions:
        first=f'original[{s1[0]}][{s1[1]}]' if s1 is not None else 'one'
        if kind=='direct': expr=first
        elif kind=='not':expr=f'self._not({first})'
        else:
            second=f'original[{s2[0]}][{s2[1]}]'
            expr=f'self._{kind}({first}, {second})'
        body.append(f'        columns[{col}].append({expr})')
    body.append('        return columns')
    return source.replace(needle,'\n'.join(body)+'\n')

# Predicted correction score uses only retained semantic signals. Final ranking
# always builds actual candidate and checks rounded results on fixed subsets.
def actions_for(ds):
    removed=sum((weight[s] for s in ds),np.zeros(len(ref)))
    remaining=[s for s in obs if s not in ds]
    candidates=[()]
    ranked=[]
    for s in remaining:
        bit=slot_values[s]
        for col in range(4,10):
            for kind,signal in (('direct',bit),('not',1-bit)):
                delta=removed-signal*(1<<col)
                score=np.mean((ref-np.floor((parent_raw-delta)/128+.5))**2)
                score+=.00003*(col-4)+.0001
                ranked.append((score,(col,kind,s,None),signal*(1<<col)))
    for col in range(4,10):
        delta=removed-(1<<col)
        ranked.append((np.mean((ref-np.floor((parent_raw-delta)/128+.5))**2)+.00007,(col,'direct',None,None),np.full(len(ref),1<<col)))
    ranked.sort(key=lambda t:t[0])
    candidates += [(x[1],) for x in ranked[:5]]
    for _,first,signal in ranked[:3]:
        residual=removed-signal
        second=sorted(ranked,key=lambda x:np.mean((ref-np.floor((parent_raw-residual+x[2])/128+.5))**2)+.0002)[0][1]
        if first != second:candidates.append((first,second))
    # Shared two-input predicates offer small network/decision-stump alternatives.
    best_obs=sorted(remaining,key=lambda s:abs(np.mean((slot_values[s]-.5)*removed)),reverse=True)[:4]
    for s1 in best_obs:
        for s2 in best_obs:
            if s1>=s2:continue
            for kind in ('and','or','xor'):
                x,y=slot_values[s1],slot_values[s2]
                v={'and':x*y,'or':np.maximum(x,y),'xor':np.abs(x-y)}[kind]
                for col in (5,6,7,8):
                    delta=removed-v*(1<<col)
                    sc=np.mean((ref-np.floor((parent_raw-delta)/128+.5))**2)+.0004
                    ranked.append((sc,(col,kind,s1,s2),v*(1<<col)))
    ranked.sort(key=lambda t:t[0]); candidates += [(x[1],) for x in ranked[:2]]
    return candidates

manifest={'seed':20260223,'start_monotonic':start,'deadline_monotonic':deadline,
          'original_column_sizes':list(map(len,original)),'parent':{'gate_cost':969.2,'evm_db':-57.84158629896105,'partial_product_count':92},'trials':[]}
normalized=lambda x: tuple(map(int,x))
def metric(circ, cases):
    raw=np.asarray(circ.simulate_many(cases.tolist()),dtype=np.float64)
    real=(cases[:,0].astype(np.float64)*cases[:,1]+cases[:,2]*cases[:,3])/128
    err=real-np.floor(raw/128+.5)
    return float(np.mean(err*err))

best=[]
file_serial = 0
for ds in chosen:
    if len(manifest['trials'])>=80 or time.monotonic()>=deadline-90:break
    shortlist=[]
    for actions in actions_for(ds):
        if time.monotonic()>=deadline-90:break
        text=render(ds,actions)
        path=TRIALS / f'tmp_{file_serial:05d}.py'
        file_serial += 1
        path.write_text(text)
        try:
            sp=importlib.util.spec_from_file_location('screened_trial',path)
            trialmod=importlib.util.module_from_spec(sp);sp.loader.exec_module(trialmod)
            circuit=trialmod.build_circuit()
            score=metric(circuit,small)
            cost=circuit.gatecost().total
            count=circuit.partial_product_count
        except Exception as exc:
            print('failed trial',str(exc),flush=True);continue
        shortlist.append((score,cost,count,actions,path))
    if not shortlist:continue
    # One actual circuit per deletion set advances to larger validation subset.
    shortlist.sort(key=lambda x:(x[0]-.00006*(969.2-x[1]),x[1]))
    for score,cost,count,actions,path in shortlist[:1]:
        if time.monotonic()>=deadline-90:break
        sp=importlib.util.spec_from_file_location('validated_trial',path)
        trialmod=importlib.util.module_from_spec(sp);sp.loader.exec_module(trialmod)
        val=metric(trialmod.build_circuit(),large)
        record={'deletions':[list(x) for x in ds], 'observations':[list(s) for _,_,s,t in actions for s in (s,t) if s is not None],
                'compensation':[{'column':col,'kind':kind,'sources':[list(s) for s in (s1,s2) if s is not None]} for col,kind,s1,s2 in actions],
                'proxy':proxy(ds),'small_mse':score,'validation_mse':val,'gate_cost':cost,'partial_product_count':count,'path':str(path)}
        manifest['trials'].append(record)
        if cost<969.2 and count<92 and val<.098:
            best.append((val,cost,count,path,record))
        print('trial',len(manifest['trials']),'deleted',len(ds),'actions',len(actions),'cost',cost,'slots',count,'mse',round(val,7),flush=True)
    if len(manifest['trials'])%8==0:(HERE/'search_manifest.json').write_text(json.dumps(manifest,indent=2))

# Search is over. Preserve a completed shortlist for post-deadline full verification.
manifest['end_monotonic']=time.monotonic()
manifest['shortlist']=[{'path':str(v[3]),'validation_mse':v[0],'gate_cost':v[1],'partial_product_count':v[2]} for v in sorted(best,key=lambda x:(x[0]-.00006*(969.2-x[1]),x[1]))[:8]]
(HERE/'search_manifest.json').write_text(json.dumps(manifest,indent=2))
print('search complete',len(manifest['trials']),'shortlisted',len(best),'elapsed',time.monotonic()-start,flush=True)
