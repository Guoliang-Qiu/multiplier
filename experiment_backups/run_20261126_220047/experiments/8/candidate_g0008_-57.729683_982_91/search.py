"""Deterministic wide deletion / local-compensation search on fixed external stimulus.

The monotonic start was recorded at stage entry; never reset it on recovery.
"""
import json
import time
import random
from pathlib import Path
import sys
import numpy as np

ROOT = Path('/home/guoliang/multiplier')
EXP = ROOT / 'experiments/8/candidate_g0008_0008'
START = 96018.448750598
DEADLINE = START + 30 * 60
SEED = 830008
MAX_TRIALS = 80
sys.path[:0] = [str(ROOT.parent), str(ROOT.parent / 'open_question_solver'), str(ROOT)]
import gate_cost
from tools.circuit_kit.circuit.multiplier.tap2_9bit_multiplier import MultiplierCircuit

PARENT = gate_cost.load_module(EXP / 'parent.py').Candidate
rng = random.Random(SEED)

def within_budget(reserve=0):
    return time.monotonic() + reserve < DEADLINE

class Inspect(PARENT):
    def _compress_columns(self):
        self.original = [list(col) for col in self._columns]
        super()._compress_columns()


def trial_class(deletions, compensations):
    class Trial(PARENT):
        def _product_columns(self, a, b, c, d, zero, one):
            columns = super()._product_columns(a,b,c,d,zero,one)
            original = [list(bucket) for bucket in columns]
            for col, pos in sorted(deletions, reverse=True):
                del columns[col][pos]
            for col, source_col, source_pos in compensations:
                columns[col].append(original[source_col][source_pos] if source_col >= 0 else (one if source_col == -1 else zero))
            return columns
    return Trial


def values_for(circuit, samples, extra=()):
    """Vectorized exact Boolean node evaluation on slices of fixed stimulus."""
    n = len(samples)
    values = [None] * len(circuit.nodes)
    for bus in range(4):
        for bit, node in enumerate(circuit.input_ids[bus*9:bus*9+9]):
            values[node] = ((samples[:,bus] >> bit) & 1).astype(np.uint8)
    ones = np.ones(n, dtype=np.uint8)
    zeros = np.zeros(n, dtype=np.uint8)
    for i, node in enumerate(circuit.nodes):
        if values[i] is not None:
            continue
        kind = node.kind
        if kind == 'ZERO': values[i] = zeros
        elif kind == 'ONE': values[i] = ones
        elif kind == 'NOT': values[i] = values[node.inputs[0]] ^ 1
        elif kind in ('AND','OR','XOR'):
            x,y = (values[k] for k in node.inputs)
            values[i] = x & y if kind == 'AND' else x | y if kind == 'OR' else x ^ y
        elif kind == 'MUX_XOR':
            a,b,c,d,e = (values[k] for k in node.inputs)
            values[i] = e ^ ((a & b) | (c & d))
        else: raise ValueError(kind)
    raw = np.zeros(n,dtype=np.int64)
    for bit, node in enumerate(circuit.output_ids):
        raw += values[node].astype(np.int64) << bit
    raw[raw >= 1 << 18] -= 1 << 19
    return raw, values


def metrics(raw, samples):
    ref = (samples[:,0].astype(np.int64)*samples[:,1] + samples[:,2].astype(np.int64)*samples[:,3]).astype(np.float64)/128
    diff = ref - np.floor(raw.astype(np.float64)/128 + .5)
    evm = float(20*np.log10(np.linalg.norm(diff)/np.linalg.norm(ref)))
    return dict(evm_db=evm, rmse=float(np.sqrt(np.mean(diff**2))), bias=float(np.mean(ref-raw/128)),
                boundary_crossings=int(np.count_nonzero(diff)))


def archive():
    pop = []
    for path in sorted((ROOT/'generations').glob('*/*.json')):
        if path.name in ('archive.json','summary.json','prompts.json'): continue
        try:
            obj = json.loads(path.read_text()).get('objectives')
            if obj is not None and len(obj)==3: pop.append(tuple(float(x) for x in obj))
        except (ValueError,KeyError,TypeError): continue
    return pop


def nondominated(obj, pop):
    return not any(all(x <= y+1e-8 for x,y in zip(p,obj)) and any(x < y-1e-8 for x,y in zip(p,obj)) for p in pop)


def main():
    if not within_budget(60):
        print('deadline passed; no search')
        return
    samples=np.load(ROOT/'stimulus.npy',mmap_mode='r')
    idx=np.arange(0,len(samples),max(1,len(samples)//8192))[:8192]
    small=np.asarray(samples[idx],dtype=np.int64)
    large=np.asarray(samples[np.arange(0,len(samples),max(1,len(samples)//32768))[:32768]],dtype=np.int64)
    base=Inspect()._build_circuit()
    baseline_raw, v=values_for(base,small)
    baseline=metrics(baseline_raw,small)
    originals=base.original
    slots=[(col,pos) for col in range(11) for pos in range(len(originals[col]))]
    slot_vectors={slot:v[originals[slot[0]][slot[1]]] for slot in slots}
    # Signed weighted influence and quantization-boundary crossing explicitly enter proxy.
    ref=(small[:,0]*small[:,1]+small[:,2]*small[:,3])/128
    residual=ref-np.floor(baseline_raw/128+.5)
    ranking=[]
    for slot in slots:
        col,pos=slot
        bit=slot_vectors[slot].astype(np.float64)
        weighted=bit*(1<<col)/128
        cone=base.nodes[originals[col][pos]].kind
        proxy=float(np.mean((residual+weighted)**2)-np.mean(residual**2))
        proxy+= .00001*col - .0001*(cone in ('MUX_XOR','XOR'))
        ranking.append((proxy,slot))
    ranking.sort()
    groups=[]
    # Progressive greedy, sparse and low-column groups, bias-ranked groups, diverse restarts.
    ordered=[slot for _,slot in ranking]
    for size in (1,2,3,4,6,8,12,16,20,24):
        groups.extend([tuple(sorted(ordered[:size])), tuple(sorted(slots[:size])),
                       tuple(sorted(s for s in ordered if s[0]<=6)[:size])])
    for col in range(11):
        members=[s for s in slots if s[0] == col]
        if members: groups.append(tuple(members[:min(len(members),8)]))
    for x in range(12):
        size=[2,4,6,8,12,16,20,24][x%8]
        pool=ordered[:min(len(ordered),32+3*x)]
        groups.append(tuple(sorted(rng.sample(pool,min(size,len(pool))))) )
    repeats={}
    for slot in slots: repeats.setdefault((slot[0],originals[slot[0]][slot[1]]),[]).append(slot)
    for key, members in repeats.items():
        if len(members)>1:
            groups.append(tuple(members[:2]))
            if len(members)>2: groups.append(tuple(members[:min(6,len(members))]))
    # Retained weighted signals, constants, repeated slots and nonconsecutive columns.
    seen=set(); records=[]; population=archive(); best=None
    baseline_cost=base.gatecost().total
    (EXP/'parent_measurement.json').write_text(json.dumps(dict(cost=baseline_cost,slots=base.partial_product_count,
        full_evm_db=-57.99331559074916, screen=baseline, original_columns=[[int(x) for x in c] for c in originals],
        population_size=len(population),start=START,deadline=DEADLINE,seed=SEED),indent=2))
    for group in groups:
        if len(records)>=MAX_TRIALS or not within_budget(70): break
        deletions=tuple(sorted(set(group)))
        if not deletions or len(deletions)>24 or deletions in seen: continue
        seen.add(deletions)
        delta=sum(slot_vectors[s].astype(np.int64)*(1<<s[0]) for s in deletions)
        # Nearest weighted actions ranked by mean/variance and rounded boundary error.
        candidate_actions=[()]
        sources=[]
        removed=set(deletions)
        for sc,sp in slots:
            if (sc,sp) in removed or sc<3: continue
            for target in sorted(set((sc, min(11,sc+1), max(3,sc-1)))):
                if target>15: continue
                correction=slot_vectors[(sc,sp)].astype(np.int64)*(1<<target)
                projected=baseline_raw-delta+correction
                m=metrics(projected,small)
                score=m['rmse'] + .0002*(target!=sc)+.00002*sc
                sources.append((score,(target,sc,sp),correction))
        for target in (4,5,6,7,8,9,10):
            correction=np.full(len(small),1<<target,dtype=np.int64)
            score=metrics(baseline_raw-delta+correction,small)['rmse']+.0001
            sources.append((score,(target,-1,0),correction))
        sources.sort(key=lambda x:x[0])
        candidate_actions.extend((x[1],) for x in sources[:3])
        if sources:
            first=sources[0]
            joint=[]
            for score,act,corr in sources[1:35]:
                if act==first[1]: continue
                m=metrics(baseline_raw-delta+first[2]+corr,small)
                joint.append((m['rmse']+.0003,(first[1],act)))
            if joint: candidate_actions.append(min(joint)[1])
        rank_score=float(np.mean(delta)/128 + np.std(delta)/128 + len(deletions)*-.01)
        for comp in candidate_actions:
            if len(records)>=MAX_TRIALS or not within_budget(70): break
            # Proxy is only a priority; actual circuit and all output-rounding boundaries determine acceptance.
            try:
                circuit=trial_class(deletions,comp)()._build_circuit()
                cost=circuit.gatecost().total
                if cost>=baseline_cost+20: continue
                raw,_=values_for(circuit,small)
                score=metrics(raw,small)
                if score['evm_db']>-57.43: continue
                bigraw,_=values_for(circuit,large)
                bigscore=metrics(bigraw,large)
                trial_id=len(records)
                record=dict(id=trial_id,deletions=deletions,compensations=comp,seed=SEED,
                            proxy=rank_score,small=score,validation=bigscore,cost=cost,
                            slots=circuit.partial_product_count,observations=[(c,p) for _,c,p in comp if c>=0])
                records.append(record)
                directory=EXP/f'trial_{trial_id:03d}'
                directory.mkdir(exist_ok=True)
                (directory/'metrics.json').write_text(json.dumps(record,indent=2))
                obj=(cost,bigscore['evm_db'],circuit.partial_product_count)
                if bigscore['evm_db'] < -57.59 and nondominated(obj,population) and (
                    best is None or (obj[2],obj[0],obj[1]) < (best['slots'],best['cost'],best['validation']['evm_db'])):
                    best=record
                    (EXP/'shortlist.json').write_text(json.dumps(best,indent=2))
            except Exception as error:
                (EXP/'errors.log').open('a').write(f'{deletions} {comp}: {error}\n')
        (EXP/'manifest.json').write_text(json.dumps(dict(start=START,deadline=DEADLINE,seed=SEED,
            evaluated=len(records),tested_groups=len(seen),best=best,records=records),indent=2))
    print(json.dumps(dict(remaining=DEADLINE-time.monotonic(),trials=len(records),groups=len(seen),best=best)))


def continue_search():
    """Resume recorded manifest; screen singleton and paired patterns, never reset clock."""
    if not within_budget(75): return
    manifest=json.loads((EXP/'manifest.json').read_text())
    records=manifest['records']; previous={(tuple(map(tuple,r['deletions'])),tuple(map(tuple,r['compensations']))) for r in records}
    samples=np.load(ROOT/'stimulus.npy',mmap_mode='r')
    small=np.asarray(samples[np.arange(0,len(samples),128)[:8192]],dtype=np.int64)
    large=np.asarray(samples[np.arange(0,len(samples),32)[:32768]],dtype=np.int64)
    base=Inspect()._build_circuit(); cols=base.original
    slots=[(col,pos) for col in range(4,11) for pos in range(len(cols[col]))]
    base_raw, v=values_for(base,small)
    ref=(small[:,0]*small[:,1]+small[:,2]*small[:,3])/128
    baseline_error=ref-np.floor(base_raw/128+.5)
    slot_data={s:v[cols[s[0]][s[1]]].astype(np.int64) for s in slots}
    ranked=[]
    for s in slots:
        diff=slot_data[s]*(1<<s[0]); new=ref-np.floor((base_raw-diff)/128+.5)
        ranked.append((float(np.mean(new*new)-np.mean(baseline_error**2)),s))
    ranked.sort()
    best=manifest.get('best'); population=archive()
    singles=[(s,) for _,s in ranked]
    pairs=[]
    for i,(_,s) in enumerate(ranked[:22]):
        for _,t in ranked[i+1:30]:
            if s==t: continue
            delta=(slot_data[s]*(1<<s[0])+slot_data[t]*(1<<t[0]))
            new=ref-np.floor((base_raw-delta)/128+.5)
            pairs.append((float(np.mean(new*new)-np.mean(baseline_error**2)),tuple(sorted((s,t)))))
    pairs.sort()
    groups=singles+ [p for _,p in pairs[:40]]
    for group in groups:
        if len(records)>=MAX_TRIALS or not within_budget(75): break
        if all(s[0] == 4 and cols[s[0]][s[1]]==base._zero for s in group): continue
        delta=sum((slot_data[s]*(1<<s[0]) for s in group),np.zeros(len(small),dtype=np.int64))
        # Coordinate descent over weighted compensation actions; real circuit screening follows.
        possible=[()]
        scored=[]
        for s in slots:
            if s in group or s[0]>9: continue
            for target in range(4,min(11,s[0]+3)):
                action=(target,s[0],s[1]); corr=slot_data[s]*(1<<target)
                diff=ref-np.floor((base_raw-delta+corr)/128+.5)
                scored.append((float(np.mean(diff*diff)),action,corr))
        for target in range(4,11):
            diff=ref-np.floor((base_raw-delta+(1<<target))/128+.5)
            scored.append((float(np.mean(diff*diff)),(target,-1,0),np.full(len(small),1<<target)))
        scored.sort(key=lambda x:(x[0],x[1]))
        possible.extend([(x[1],) for x in scored[:2]])
        if scored:
            joint=[]
            for item in scored[1:20]:
                diff=ref-np.floor((base_raw-delta+scored[0][2]+item[2])/128+.5)
                joint.append((float(np.mean(diff*diff)),(scored[0][1],item[1])))
            possible.append(min(joint)[1])
        for comp in possible:
            if len(records)>=MAX_TRIALS or not within_budget(75): break
            key=(tuple(group),tuple(comp))
            if key in previous: continue
            previous.add(key)
            circuit=trial_class(group,comp)()._build_circuit()
            cost=circuit.gatecost().total
            if cost>base.gatecost().total+10: continue
            raw,_=values_for(circuit,small)
            score=metrics(raw,small)
            if score['evm_db']>-57.36: continue
            big_raw,_=values_for(circuit,large)
            large_score=metrics(big_raw,large)
            rec=dict(id=len(records),deletions=group,compensations=comp,seed=SEED,
                     proxy=float(np.mean(delta)/128+np.std(delta)/128-.01*len(group)),
                     small=score,validation=large_score,cost=cost,slots=circuit.partial_product_count,
                     observations=[(c,p) for _,c,p in comp if c>=0])
            records.append(rec)
            directory=EXP/f'trial_{rec["id"]:03d}'
            directory.mkdir(exist_ok=True)
            (directory/'metrics.json').write_text(json.dumps(rec,indent=2))
            obj=(cost,large_score['evm_db'],circuit.partial_product_count)
            if large_score['evm_db'] < -57.58 and nondominated(obj,population) and (best is None or
               (obj[2],obj[0],obj[1])<(best['slots'],best['cost'],best['validation']['evm_db'])):
                best=rec
                (EXP/'shortlist.json').write_text(json.dumps(best,indent=2))
        manifest.update(records=records,evaluated=len(records),best=best,continuation_tested=len(previous))
        (EXP/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(dict(remaining=DEADLINE-time.monotonic(),tested=len(previous),trials=len(records),best=best)))


def predicate_search():
    """Screen retained-observation decision stumps and two-input shared predicates."""
    if not within_budget(90): return
    manifest=json.loads((EXP/'manifest.json').read_text()); records=manifest['records']
    samples=np.load(ROOT/'stimulus.npy',mmap_mode='r')
    small=np.asarray(samples[np.arange(0,len(samples),128)[:8192]],dtype=np.int64)
    large=np.asarray(samples[np.arange(0,len(samples),32)[:32768]],dtype=np.int64)
    base=Inspect()._build_circuit(); cols=base.original
    raw, v=values_for(base,small)
    ref=(small[:,0]*small[:,1]+small[:,2]*small[:,3])/128
    population=archive(); best=manifest.get('best')
    obs=[]
    for c in range(4,11):
        for p,node in enumerate(cols[c]):
            if node not in (base._zero,base._one): obs.append(('slot',c,p,node))
    for bus in range(4):
        for bit,node in enumerate(base.input_ids[bus*9:bus*9+9]):obs.append(('input',bus,bit,node))
    # Search proxy uses actual rounded output and weighted target mismatch; no sampled don't-care claims.
    trial_specs=[]
    for deletion in [(c,p) for c in range(4,11) for p,node in enumerate(cols[c]) if node not in (base._zero,base._one)]:
        c,p=deletion; target=v[cols[c][p]].astype(np.int64)
        perturbed=raw-target*(1<<c)
        actions=[]
        for kind,x,y,n in obs:
            if kind=='slot' and (x,y)==deletion: continue
            if n==cols[c][p]:continue
            z=v[n].astype(np.int64)
            for op,pred in [('direct',z),('not',1-z)]:
                err=ref-np.floor((perturbed+pred*(1<<c))/128+.5)
                obj=float(np.mean(err*err))+.00002*(op=='not')
                actions.append((obj,(op,(kind,x,y),None),float(np.mean(target!=pred))))
        # Expand the best retained observations with genuine two-input AND/OR/XOR stumps.
        feature_rank=sorted((float(np.mean(target!=v[n])),ix) for ix,(_,_,_,n) in enumerate(obs) if n!=cols[c][p])[:18]
        for i,(_,idx1) in enumerate(feature_rank):
            aa=v[obs[idx1][3]].astype(np.int64)
            for _,idx2 in feature_rank[i+1:]:
                bb=v[obs[idx2][3]].astype(np.int64)
                for op,pred in (('and',aa&bb),('or',aa|bb),('xor',aa^bb)):
                    err=ref-np.floor((perturbed+pred*(1<<c))/128+.5)
                    obj=float(np.mean(err*err))+.00003*(op=='xor')
                    actions.append((obj,(op,obs[idx1][:3],obs[idx2][:3]),float(np.mean(target!=pred))))
        actions.sort()
        for objective,action,bit_error in actions[:3]:
            trial_specs.append((objective,deletion,action,bit_error))
    trial_specs.sort()
    # Existing 80-config ceiling is lifetime total, not per recovery invocation.
    previous={(tuple(map(tuple,r['deletions'])),str(r.get('predicate'))) for r in records}
    for objective,deletion,action,bit_error in trial_specs:
        if len(records)>=MAX_TRIALS or not within_budget(90):break
        key=((deletion,),str(action))
        if key in previous: continue
        previous.add(key)
        op,left,right=action
        class Conditional(PARENT):
            def _product_columns(self,a,b,c,d,zero,one):
                columns=super()._product_columns(a,b,c,d,zero,one)
                original=[list(bucket) for bucket in columns]
                def observed(spec):
                    typ,x,y=spec
                    return original[x][y] if typ=='slot' else (a,b,c,d)[x][y]
                x=observed(left)
                if op=='direct': pred=x
                elif op=='not':pred=self._not(x)
                else:
                    y=observed(right)
                    pred= {'and':self._and,'or':self._or,'xor':self._xor}[op](x,y)
                del columns[deletion[0]][deletion[1]]
                columns[deletion[0]].append(pred)
                return columns
        try:
            circuit=Conditional()._build_circuit();cost=circuit.gatecost().total
            if cost>=996.8:continue
            candidate_raw,_=values_for(circuit,small)
            screen=metrics(candidate_raw,small)
            if screen['evm_db']>-57.4:continue
            validation_raw,_=values_for(circuit,large)
            validation=metrics(validation_raw,large)
            record=dict(id=len(records),deletions=[deletion],compensations=[(deletion[0],action)],
                        predicate=action,observations=[left,right] if right else [left],
                        seed=SEED,proxy=objective,bit_error=bit_error,small=screen,
                        validation=validation,cost=cost,slots=circuit.partial_product_count)
            records.append(record)
            directory=EXP/f'trial_{record["id"]:03d}';directory.mkdir(exist_ok=True)
            (directory/'metrics.json').write_text(json.dumps(record,indent=2))
            obj=(cost,validation['evm_db'],circuit.partial_product_count)
            if validation['evm_db']<-57.55 and nondominated(obj,population) and (best is None or
              (obj[2],obj[0],obj[1])<(best['slots'],best['cost'],best['validation']['evm_db'])):
                best=record;(EXP/'shortlist.json').write_text(json.dumps(best,indent=2))
        except Exception as exc:
            (EXP/'errors.log').open('a').write(f'predicate {deletion} {action} {exc}\n')
        manifest.update(records=records,evaluated=len(records),best=best,predicates_tested=len(previous))
        (EXP/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(dict(remaining=DEADLINE-time.monotonic(),trials=len(records),predicates=len(previous),best=best)))


def wide_search():
    """Seeded beam and backward deletion with a two-signal compensation beam."""
    if not within_budget(100): return
    manifest=json.loads((EXP/'manifest.json').read_text()); records=manifest['records'];best=manifest.get('best')
    samples=np.load(ROOT/'stimulus.npy',mmap_mode='r')
    small=np.asarray(samples[np.arange(0,len(samples),128)[:8192]],dtype=np.int64)
    large=np.asarray(samples[np.arange(0,len(samples),32)[:32768]],dtype=np.int64)
    parent=Inspect()._build_circuit(); cols=parent.original
    base,v=values_for(parent,small)
    ref=(small[:,0]*small[:,1]+small[:,2]*small[:,3])/128
    slots=[(c,p) for c in range(4,11) for p,node in enumerate(cols[c]) if node not in (parent._zero,parent._one)]
    vectors={s:v[cols[s[0]][s[1]]].astype(np.int64)*(1<<s[0]) for s in slots}
    obs=[('slot',c,p,node) for c in range(4,11) for p,node in enumerate(cols[c]) if node not in (parent._zero,parent._one)]
    obs += [('input',bus,bit,node) for bus in range(4) for bit,node in enumerate(parent.input_ids[bus*9:bus*9+9])]
    def mse(raw):
        delta=ref-np.floor(raw/128+.5)
        return float(np.mean(delta**2))
    # Beam search on weighted rounded proxy; score is not complete-circuit EVM.
    beam=[(mse(base),(),np.zeros(len(small),dtype=np.int64))]
    proposals=[]; seen=set()
    for depth in range(1,25):
        if not within_budget(100):break
        next_beam=[]
        for _,group,delta in beam:
            candidates=slots if depth<=4 else slots[:32]
            for s in candidates:
                if s in group:continue
                new=tuple(sorted(group+(s,)))
                if new in seen:continue
                seen.add(new)
                new_delta=delta+vectors[s]
                objective=mse(base-new_delta)
                rank=objective + .0001*depth - .000015*sum(c for c,_ in new)
                next_beam.append((rank,new,new_delta))
        if not next_beam:break
        next_beam.sort(key=lambda x:x[0]);beam=next_beam[:12]
        proposals.extend(beam[:4])
    # Dedicated bias-ranked and diverse sparse deletion patterns.
    ranked=sorted(slots,key=lambda s:(mse(base-vectors[s]),s))
    for size in (2,3,4,5,6,8,10,12,16,20,24):
        proposals.append((0,tuple(sorted(ranked[:size])),None))
        for start in (0,4,8):
            proposals.append((0,tuple(sorted(slots[start:start+size])),None))
    for _ in range(20):
        size=rng.choice((3,4,6,8,12,16,20,24))
        proposals.append((0,tuple(sorted(rng.sample(slots,size))),None))
    previous={tuple(map(tuple,r['deletions'])) for r in records}
    proposals=sorted(proposals,key=lambda x:(len(x[1]),x[0]))
    for _,group,delta in proposals:
        if len(records)>=MAX_TRIALS or not within_budget(100):break
        if group in previous:continue
        previous.add(group)
        if delta is None:delta=sum((vectors[s] for s in group),np.zeros(len(small),dtype=np.int64))
        pred=base-delta
        # Decision stumps and nearest weighted actions; search shared-feature AND gates.
        actions=[(mse(pred),(),np.zeros(len(small),dtype=np.int64))]
        for typ,x,y,node in obs:
            if (typ=='slot' and (x,y) in group):continue
            feature=v[node].astype(np.int64)
            for col in (4,5,6,7,8,9,10):
                correction=feature*(1<<col)
                score=mse(pred+correction)
                actions.append((score,((col,typ,x,y),),correction))
        for col in (4,5,6,7,8,9,10,11):
            correction=np.full(len(small),1<<col,dtype=np.int64)
            actions.append((mse(pred+correction),((col,'one',0,0),),correction))
        actions.sort(key=lambda x:x[0])
        cand=actions[:2]
        if actions:
            x=actions[0]
            double=[]
            for y in actions[1:32]:
                if y[1]==x[1] or y[1]==():continue
                double.append((mse(pred+x[2]+y[2]),x[1]+y[1],x[2]+y[2]))
            if double:cand.append(min(double,key=lambda z:z[0]))
        for proxy,comp,_ in cand:
            if len(records)>=MAX_TRIALS or not within_budget(100):break
            class Wide(PARENT):
                def _product_columns(self,a,b,c,d,zero,one):
                    columns=super()._product_columns(a,b,c,d,zero,one)
                    original=[list(bucket) for bucket in columns]
                    for col,pos in sorted(group,reverse=True):del columns[col][pos]
                    for col,typ,x,y in comp:
                        signal=one if typ=='one' else original[x][y] if typ=='slot' else (a,b,c,d)[x][y]
                        columns[col].append(signal)
                    return columns
            try:
                circuit=Wide()._build_circuit(); cost=circuit.gatecost().total
                if cost>=996.8:continue
                raw,_=values_for(circuit,small)
                screen=metrics(raw,small)
                if screen['evm_db']>-57.25:continue
                validation_raw,_=values_for(circuit,large)
                validation=metrics(validation_raw,large)
                rec=dict(id=len(records),deletions=group,compensations=comp,seed=SEED,
                         proxy=proxy,small=screen,validation=validation,cost=cost,
                         slots=circuit.partial_product_count,observations=comp)
                records.append(rec)
                path=EXP/f'trial_{rec["id"]:03d}';path.mkdir(exist_ok=True)
                (path/'metrics.json').write_text(json.dumps(rec,indent=2))
                obj=(cost,validation['evm_db'],circuit.partial_product_count)
                if validation['evm_db']<-57.48 and nondominated(obj,archive()) and (
                    best is None or (obj[2],obj[0],obj[1])<(best['slots'],best['cost'],best['validation']['evm_db'])):
                    best=rec;(EXP/'shortlist.json').write_text(json.dumps(best,indent=2))
            except Exception as exc:
                (EXP/'errors.log').open('a').write(f'wide {group} {comp} {exc}\n')
        manifest.update(records=records,evaluated=len(records),best=best,wide_sets_tested=len(previous))
        (EXP/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(dict(remaining=DEADLINE-time.monotonic(),evaluated=len(records),wide_sets=len(previous),best=best)))


def targeted_search():
    """Greedy expansion and backward deletion from best single-slot compensation."""
    if not within_budget(90):return
    manifest=json.loads((EXP/'manifest.json').read_text()); records=manifest['records']
    samples=np.load(ROOT/'stimulus.npy',mmap_mode='r')
    small=np.asarray(samples[np.arange(0,len(samples),128)[:8192]],dtype=np.int64)
    large=np.asarray(samples[np.arange(0,len(samples),32)[:32768]],dtype=np.int64)
    parent=Inspect()._build_circuit();cols=parent.original
    base,v=values_for(parent,small)
    ref=(small[:,0]*small[:,1]+small[:,2]*small[:,3])/128
    def score(raw):
        difference=ref-np.floor(raw/128+.5)
        return float(np.mean(difference*difference))
    slots=[(c,p) for c in range(4,11) for p,n in enumerate(cols[c]) if n not in (parent._zero,parent._one)]
    weighted={s:v[cols[s[0]][s[1]]].astype(np.int64)*(1<<s[0]) for s in slots}
    roots=[((4,0),('or',('input',1,1),('input',1,0))),
           ((4,2),('or',('input',3,0),('input',3,1))),
           ((4,3),('not',('slot',10,4),None)),
           ((4,4),('or',('input',2,0),('input',3,3)))]
    population=archive();best=manifest.get('best')
    for original_root,action in roots:
        if not within_budget(90) or len(records)>=MAX_TRIALS:break
        op,left,right=action
        def vector(obs):
            kind,x,y=obs
            return v[cols[x][y]] if kind=='slot' else v[parent.input_ids[x*9+y]]
        pred=vector(left).astype(np.int64)
        if op=='not':pred=1-pred
        elif op=='or':pred=pred|vector(right).astype(np.int64)
        saved=weighted[original_root]-(pred<<4)
        ranked=sorted(((score(base-saved-weighted[s]),s) for s in slots if s!=original_root),key=lambda z:z[0])
        candidates=[]
        for _,second in ranked[:12]: candidates.append((original_root,second))
        # Greedy expansion gives sparse and broad patterns; backward deletion replaces early choices.
        group=(original_root,)
        for depth in range(2,25):
            if not within_budget(90):break
            nxt=min((s for s in slots if s not in group),key=lambda s:score(base-saved-sum((weighted[t] for t in group if t!=original_root),np.zeros(len(small),dtype=np.int64))-weighted[s]))
            group=tuple(sorted(group+(nxt,)))
            if depth in (2,3,4,5,6,8,10,12,16,20,24):candidates.append(group)
        for group in candidates:
            if not within_budget(90) or len(records)>=MAX_TRIALS:break
            class Focus(PARENT):
                def _product_columns(self,a,b,c,d,zero,one):
                    columns=super()._product_columns(a,b,c,d,zero,one)
                    original=[list(bucket) for bucket in columns]
                    def observe(s):
                        kind,x,y=s
                        return original[x][y] if kind=='slot' else (a,b,c,d)[x][y]
                    signal=observe(left)
                    if op=='not':signal=self._not(signal)
                    elif op=='or':signal=self._or(signal,observe(right))
                    for c,p in sorted(group,reverse=True):del columns[c][p]
                    columns[4].append(signal)
                    return columns
            circuit=Focus()._build_circuit();cost=circuit.gatecost().total
            raw,_=values_for(circuit,small);screen=metrics(raw,small)
            if screen['evm_db']>-57.23:continue
            valraw,_=values_for(circuit,large);validation=metrics(valraw,large)
            rec=dict(id=len(records),deletions=group,compensations=[(4,action)],
                     observations=[left,right] if right else [left],seed=SEED,
                     proxy=score(base-saved-sum((weighted[s] for s in group if s!=original_root),np.zeros(len(small),dtype=np.int64))),
                     small=screen,validation=validation,cost=cost,slots=circuit.partial_product_count)
            records.append(rec);path=EXP/f'trial_{rec["id"]:03d}';path.mkdir(exist_ok=True)
            (path/'metrics.json').write_text(json.dumps(rec,indent=2))
            obj=(cost,validation['evm_db'],circuit.partial_product_count)
            if validation['evm_db']<-57.50 and nondominated(obj,population) and (best is None or
              (obj[2],obj[0],obj[1])<(best['slots'],best['cost'],best['validation']['evm_db'])):
                best=rec;(EXP/'shortlist.json').write_text(json.dumps(best,indent=2))
            manifest.update(records=records,evaluated=len(records),best=best,focus_tested=group)
            (EXP/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(dict(remaining=DEADLINE-time.monotonic(),evaluated=len(records),best=best)))

if __name__=='__main__':targeted_search()
