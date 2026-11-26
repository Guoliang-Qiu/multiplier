"""Continuation: real-circuit-guided deterministic greedy and restart beam search."""
import json, time, os, sys, random, subprocess, importlib.util
from pathlib import Path
import numpy as np
ROOT=Path('/home/guoliang/multiplier'); EXP=ROOT/'experiments/5/candidate_g0005_0000'
STIM=ROOT/'stimulus.npy'; PARENT=EXP/'parent.py'
START=time.monotonic(); DEADLINE=START+30*60
sys.path.insert(0,'/home/guoliang/open_question_solver')
sys.path.insert(0,str(ROOT))
sp=importlib.util.spec_from_file_location('frozen_parent_wide_second',PARENT)
parent=importlib.util.module_from_spec(sp);sp.loader.exec_module(parent)
source=PARENT.read_text()
samples=np.load(STIM,mmap_mode='r');small=np.asarray(samples[::256],dtype=np.int64)
large=np.asarray(samples[::32],dtype=np.int64)
reference=(small[:,0]*small[:,1]+small[:,2]*small[:,3])/128.0
denominator=np.mean(reference**2)
def evm(raw,ref=reference,denom=denominator):
    return float(10*np.log10(np.mean((ref-np.floor(raw/128.0+.5))**2)/denom))
c=parent.Candidate();a,b,cc,d,z,o=c.setup(); cols=c._product_columns(a,b,cc,d,z,o)
keys=[(col,pos) for col in range(3,11) for pos,n in enumerate(cols[col]) if n not in (z,o)]
arch=json.loads((ROOT/'generations/pareto_archive/archive.json').read_text())
pop=[x['objectives'] for x in arch['records']]
def nondominated(obj):
    return not any(all(x<=y+1e-8 for x,y in zip(other,obj)) and any(x<y-1e-8 for x,y in zip(other,obj)) for other in pop)
manifest=json.loads((EXP/'search_manifest.json').read_text());manifest['second_start_monotonic']=START
old=len(manifest['trials']);counter=old
cache={};best=None
seed=20260506;rng=random.Random(seed)
def emit(ds,add,path):
    patch='''        # Explicitly remove ORIGINAL weighted column positions in reverse order.
        for col, pos in %r:
            all_columns[col].pop(pos)
        # Conditional local pre-compression correction bits; no numeric correction.
        for col, first, gate, second in %r:
            if first == -1: bit = one
            else:
                buses = (a,b,c,d)
                x = buses[first//9][first%%9]
                if gate == 'wire': bit = x
                elif gate == 'not': bit = self._not(x)
                elif gate == 'and': bit = self._and(x,buses[second//9][second%%9])
                elif gate == 'or': bit = self._or(x,buses[second//9][second%%9])
                else: bit = self._xor(x,buses[second//9][second%%9])
            all_columns[col].append(bit)
'''%(tuple(sorted(ds,reverse=True)),tuple(add))
    path.write_text(source.replace('        return all_columns\n',patch+'        return all_columns\n'))
def candidate_metrics(ds,add=(),validate=False):
    global counter,best
    signature=(tuple(sorted(ds)),tuple(add))
    if signature in cache:return cache[signature]
    if counter>=80 or time.monotonic()>DEADLINE-65:return None
    counter+=1
    trial=EXP/'trials'/f'trial_{counter:03d}';trial.mkdir(parents=True,exist_ok=True)
    path=trial/'candidate.py';emit(ds,add,path)
    rec={'index':counter,'seed':seed,'deletions':list(sorted(ds)),'compensation':list(add)}
    try:
        sp=importlib.util.spec_from_file_location(f'wide_search_{counter}',path)
        mod=importlib.util.module_from_spec(sp);sp.loader.exec_module(mod)
        circuit=mod.build_circuit();circuit.validate()
        cost=circuit.gatecost().total
        rec.update(gate_cost=cost,partial_product_count=circuit.partial_product_count)
        assert circuit.partial_product_count==101-len(ds)+len(add)
        raw=np.asarray(circuit.simulate_many(small.tolist(),chunk_size=512),dtype=np.int64)
        rec['screen_evm_db']=evm(raw)
        if validate or (rec['screen_evm_db'] < -57.48 and (cost<1020 or len(ds)>=8)):
            ll=np.asarray(circuit.simulate_many(large.tolist(),chunk_size=512),dtype=np.int64)
            ref=(large[:,0]*large[:,1]+large[:,2]*large[:,3])/128.0
            rec['validation_evm_db']=evm(ll,ref,np.mean(ref*ref))
            if rec['validation_evm_db']<-57.53 and nondominated((cost,rec['validation_evm_db'],circuit.partial_product_count)) and time.monotonic()+52<DEADLINE:
                commands={}
                for tool in ('gate_cost.py','eval.py'):
                    args=[sys.executable,str(ROOT/tool),str(path)]
                    if tool=='eval.py':args+=['--stimulus-file',str(STIM)]
                    r=subprocess.run(args,text=True,capture_output=True,timeout=55,cwd=ROOT)
                    if r.returncode:raise RuntimeError(r.stderr)
                    commands[tool]=json.loads(r.stdout)
                rec['complete_gate_cost']=commands['gate_cost.py']
                rec['complete_metrics']=commands['eval.py']
                obj=(commands['gate_cost.py']['gate_cost'],commands['eval.py']['evm_db'],commands['gate_cost.py']['partial_product_count'])
                if obj[1]<-57.6 and nondominated(obj):
                    manifest['finalists'].append(rec)
                    if best is None or obj[0]<best[0][0] or (obj[0]==best[0][0] and obj[1]<best[0][1]):best=(obj,path,rec)
    except Exception as e:rec['failure']=repr(e)
    cache[signature]=rec
    manifest['trials'].append(rec)
    (trial/'metrics.json').write_text(json.dumps(rec,indent=2)+'\n')
    (EXP/'search_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return rec

# Characterize every distinct single removal with real rounded error, rather than
# trusting the linear weighted proxy near the nonlinear column-3 compressor.
for k in keys:
    if time.monotonic()>DEADLINE-65 or counter>=80:break
    candidate_metrics((k,))
print('single trials',counter,'seconds left',int(DEADLINE-time.monotonic()),flush=True)
# Beam search: greedy addition from the empirically best one-slot seeds;
# backward deletion checks removal of a previously selected slot.
singles=sorted((r for r in cache.values() if r and len(r['deletions'])==1 and 'screen_evm_db' in r),key=lambda r:r['screen_evm_db']+.004*r['gate_cost'])
beam=[tuple(map(tuple,r['deletions'])) for r in singles[:10]]
for width in range(2,25):
    if time.monotonic()>DEADLINE-65 or counter>=80:break
    proposed=[]
    for rank,seedset in enumerate(beam[:5]):
        eligible=[k for k in keys if k not in seedset]
        # Low-cost columns and diverse high-weight offsets both receive restarts.
        sampled=rng.sample(eligible,min(len(eligible),8))
        sampled+=eligible[rank*5:rank*5+5]
        for k in sampled:
            if time.monotonic()>DEADLINE-65 or counter>=80:break
            ds=tuple(sorted(set(seedset+(k,))))
            if len(ds)!=width:continue
            rec=candidate_metrics(ds)
            if rec and 'screen_evm_db' in rec:proposed.append((rec['screen_evm_db']+.007*(rec['gate_cost']-1020)-.04*len(ds),ds))
    if not proposed:break
    proposed.sort();beam=[ds for _,ds in proposed[:8]]
    print('width',width,'trials',counter,'best',best[0] if best else None,'remaining',int(DEADLINE-time.monotonic()),flush=True)
# Repair selected promising larger deletion sets through deterministic coordinate
# descent over 0/1 constants, signed input bits and two-input shared predicates.
ranked=sorted((r for r in cache.values() if r and len(r['deletions'])>=4 and 'screen_evm_db' in r),key=lambda r:(r['screen_evm_db']+.01*r['gate_cost']-.03*len(r['deletions'])))
for base in ranked[:8]:
    if time.monotonic()>DEADLINE-65 or counter>=80:break
    ds=tuple(map(tuple,base['deletions']));add=[]
    score=base['screen_evm_db']
    for step in range(8):
        if time.monotonic()>DEADLINE-65 or counter>=80:break
        probes=[]
        for col in (5,6,7,8,9,10,11,12):
            probes.append((col,-1,'one',0))
            for bit in (0,1,2,9,10,11,18,19,20,27,28,29):
                probes.extend(((col,bit,'wire',0),(col,bit,'not',0)))
        rng.shuffle(probes)
        for correction in probes[:min(3,80-counter)]:
            if time.monotonic()>DEADLINE-65 or counter>=80:break
            rec=candidate_metrics(ds,tuple(add+[correction]))
            if rec and rec.get('screen_evm_db',100)<score-.015:
                score=rec['screen_evm_db'];winner=correction
        if 'winner' not in locals():break
        add.append(winner);del winner
manifest['second_end_monotonic']=time.monotonic()
manifest['trial_count']=counter
manifest['chosen']=best[2] if best else None
(EXP/'search_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print('SEARCH_COMPLETE',counter,'best',best[0] if best else None,flush=True)
