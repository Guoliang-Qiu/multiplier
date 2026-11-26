"""Deterministic bounded wide partial-product search; original deadline persists on disk."""
import json
import time
from pathlib import Path
ROOT = Path(__file__).resolve().parent
CLOCK = ROOT / 'deadline.json'
if not CLOCK.exists():
    start = time.monotonic()
    deadline = start + 30 * 60
    CLOCK.write_text(json.dumps({'start': start, 'deadline': deadline, 'seed': 140000, 'wall_start': time.time()}, indent=2) + '\n')
else:
    timing = json.loads(CLOCK.read_text())
    start, deadline = timing['start'], timing['deadline']

if __name__ == '__main__':
    import sys
    import random
    import numpy as np
    sys.path.insert(0, str(ROOT.parents[2]))
    import gate_cost
    import eval as evaluator
    from tools.circuit_kit.circuit.simulation import _simulate_packed_values
    parent_path = ROOT.parents[2] / 'generations/14/candidate_g0014_0000.py'
    Parent = gate_cost.load_module(parent_path).Candidate
    source = parent_path.read_text()
    workload = np.load(ROOT.parents[2] / 'stimulus.npy', mmap_mode='r')
    rng = random.Random(140000)
    subset = workload[np.linspace(0, len(workload)-1, 4096, dtype=int)].astype(np.int64)
    validation = workload[np.linspace(0, len(workload)-1, 16384, dtype=int)].astype(np.int64)
    class Probe(Parent):
        def _compress_columns(self):
            self.original = [bucket[:] for bucket in self._columns]
            super()._compress_columns()
    base = Probe()._build_circuit()
    slots = [(k,j) for k,b in enumerate(base.original) if k<=10 for j,n in enumerate(b) if n!=base._one]
    print('parent',base.gatecost().total,base.partial_product_count,'slots',len(slots),'remaining',deadline-time.monotonic(),flush=True)
    def simulate(c, samples):
        return np.asarray(c.simulate_many(samples.tolist()), dtype=np.int64)
    parent_raw=simulate(base,subset)
    reference=(subset[:,0]*subset[:,1]+subset[:,2]*subset[:,3]).astype(np.float64)/128
    denominator=np.mean(reference**2)
    def evm(raw, samples):
        ref=(samples[:,0]*samples[:,1]+samples[:,2]*samples[:,3]).astype(np.float64)/128
        err=ref-np.floor(raw.astype(float)/128+.5)
        return float(10*np.log10(np.mean(err**2)/np.mean(ref**2)))
    def node_values(c, samples):
        values={n:np.empty(len(samples),dtype=np.uint8) for b in base.original for n in b}
        for offset in range(0,len(samples),64):
            v=_simulate_packed_values(c,samples[offset:offset+64].tolist(),input_width=9)
            for n in values:
                values[n][offset:offset+64]=np.fromiter(((v[n]>>i)&1 for i in range(min(64,len(samples)-offset))),dtype=np.uint8)
        return values
    signals=node_values(base,subset)
    contrib={(k,j):signals[base.original[k][j]].astype(np.int32)*(1<<k) for k,j in slots}
    # Proxy includes exact output-rounding crossings, bias, variance, shared-gate savings and slot count.
    existing=np.floor(parent_raw/128+.5)
    def proxy(group):
        displacement=sum((contrib[s] for s in group),np.zeros(len(subset),dtype=np.int32))
        approx=np.floor((parent_raw-displacement)/128+.5)
        residual=reference-approx
        unique=len(set(base.original[k][j] for k,j in group))
        return float(np.mean(residual**2)/denominator*1e5 - .00005*len(group)-.00002*unique + .000001*abs(np.mean(displacement)))
    ranked=sorted(slots,key=lambda s:(proxy((s,)),s))
    # Progressive seeded greedy, beam, backward pruning, sparse and contiguous groups.
    groups=[]; seen=set()
    def enqueue(group):
        group=tuple(sorted(set(group)))
        if group and len(group)<=24 and group not in seen:
            seen.add(group);groups.append(group)
    for k in range(1,25):
        enqueue(ranked[:k])
        enqueue(sorted(slots,key=lambda s:(s[0],s[1]))[:k])
        enqueue(sorted(slots,key=lambda s:(-s[0],s[1]))[:k])
    beam=[()]
    for depth in range(1,25):
        if time.monotonic()>=deadline:break
        expanded=[]
        for group in beam:
            for slot in ranked[:min(len(slots),max(14,depth*3))]:
                if slot not in group:
                    candidate=tuple(sorted((*group,slot)))
                    expanded.append((proxy(candidate),candidate))
        beam=[g for _,g in sorted(set(expanded))[:5]]
        for group in beam:enqueue(group)
    for restart in range(16):
        if time.monotonic()>=deadline:break
        group=set(rng.sample(slots,rng.randint(3,24)))
        for iteration in range(90):
            if time.monotonic()>=deadline:break
            mutation=set(group)
            slot=rng.choice(slots)
            if slot in mutation:mutation.remove(slot)
            elif len(mutation)<24:mutation.add(slot)
            if mutation and proxy(mutation)<proxy(group):group=mutation
        enqueue(group)
        for slot in sorted(group,key=lambda s:proxy(group-{s}))[:4]:enqueue(group-{slot})
    groups.sort(key=lambda g:(proxy(g),len(g),g))
    # Candidate actions are selected from meaningful retained pre-compression semantic nodes.
    observations=[('one',None,np.ones(len(subset),dtype=np.int32))]
    for bus in range(4):
        for bit in range(9):
            val=((subset[:,bus]>>bit)&1).astype(np.int32)
            observations.extend([(f'{"abcd"[bus]}[{bit}]',None,val),(f'self._not({"abcd"[bus]}[{bit}])',None,1-val)])
    for k,j in slots:
        if k>8:continue
        n=base.original[k][j]
        if base.nodes[n].kind not in ('OR','AND','MUX_XOR'):continue
        observations.append((f'original[{k}][{j}]',(k,j),signals[n].astype(np.int32)))
    def optimize(group):
        deleted=sum((contrib[s] for s in group),np.zeros(len(subset),dtype=np.int32))
        current=np.zeros(len(subset),dtype=np.int32)
        actions=[]
        # Coordinate descent over weighted output bits and greedy observation predicates.
        for iteration in range(min(8,max(2,len(group)//2))):
            if time.monotonic()>=deadline:break
            best=None
            for col in range(4,11):
                for expression, loc, val in observations:
                    if loc in group:continue
                    adjustment=val*(1<<col)
                    approx=np.floor((parent_raw-deleted+current+adjustment)/128+.5)
                    residue=reference-approx
                    objective=float(np.mean(residue**2)/denominator*1e5 + .00014*(len(actions)+1) + .000006*(expression!='one'))
                    if best is None or objective<best[0]:best=(objective,col,expression,loc,adjustment)
            before=float(np.mean((reference-np.floor((parent_raw-deleted+current)/128+.5))**2)/denominator*1e5)
            if best is None or best[0]>=before-.000005:break
            _,col,expression,loc,delta=best
            current+=delta;actions.append((col,expression,loc))
        return actions
    def make_class(group,actions):
        class Trial(Parent):
            def _product_columns(self,a,b,c,d,zero,one):
                cols=super()._product_columns(a,b,c,d,zero,one)
                original=[bucket[:] for bucket in cols]
                for k,j in sorted(group,reverse=True):cols[k].pop(j)
                for col,expression,loc in actions:
                    if loc is not None:node=original[loc[0]][loc[1]]
                    else:node=one if expression=='one' else eval(expression,{'self':self,'a':a,'b':b,'c':c,'d':d})
                    cols[col].append(node)
                return cols
        return Trial
    manifest={'seed':140000,'start':start,'deadline':deadline,'parent':{'gate_cost':969.0,'evm_db':-58.026732013627964,'partial_product_count':93},'trials':[]}
    population=json.loads((ROOT.parents[2]/'generations/pareto_archive/archive.json').read_text())['records']
    objectives=[rec['objectives'] for rec in population]
    print('archive population',len(objectives),'proxy groups',len(groups),flush=True)
    shortlisted=[]
    for group in groups:
        if len(manifest['trials'])>=80 or time.monotonic()>deadline-70:break
        actions=optimize(group)
        if time.monotonic()>deadline-65:break
        trial_index=len(manifest['trials'])
        trial_dir=ROOT/'trials'/f'{trial_index:03d}'
        trial_dir.mkdir(parents=True,exist_ok=True)
        trial=make_class(group,actions)()._build_circuit()
        cost=trial.gatecost().total
        screen=evm(simulate(trial,subset),subset)
        item={'deletions':group,'actions':actions,'proxy':proxy(group),'gate_cost':cost,'partial_product_count':trial.partial_product_count,'screen_evm_db':screen}
        if screen < -57.46 and cost<970:
            item['validation_evm_db']=evm(simulate(trial,validation),validation)
            if item['validation_evm_db'] < -57.52:
                shortlisted.append((item['validation_evm_db'],trial_index,group,actions))
        (trial_dir/'metrics.json').write_text(json.dumps(item,indent=2)+'\n')
        manifest['trials'].append(item)
        if trial_index%10==0:
            print('trial',trial_index,'deletions',len(group),'actions',len(actions),'cost',cost,'screen',screen,'remaining',deadline-time.monotonic(),flush=True)
            (ROOT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    # Reserve completed shortlisted configuration; finalization outside search deadline.
    shortlisted.sort(key=lambda x:(manifest['trials'][x[1]]['gate_cost'],x[0],manifest['trials'][x[1]]['partial_product_count']))
    manifest['shortlist']=[x[1] for x in shortlisted]
    (ROOT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('completed',len(manifest['trials']),'shortlist',manifest['shortlist'][:12],'remaining',deadline-time.monotonic(),flush=True)
    if shortlisted:
        _,idx,group,actions=shortlisted[0]
        insertion='''        # Wide mutation: delete original positions in reverse order, then insert\n        # explicit weighted compensation before the unchanged compressor.\n        original = [bucket[:] for bucket in cols]\n'''
        for k,j in sorted(group,reverse=True):insertion+=f'        cols[{k}].pop({j})\n'
        for col,expression,loc in actions:
            node=f'original[{loc[0]}][{loc[1]}]' if loc is not None else ('one' if expression=='one' else expression)
            insertion+=f'        cols[{col}].append({node})\n'
        target='        return cols\n\n    def _compress_columns(self):'
        assert source.count(target)==1
        finalist=source.replace(target,insertion+target)
        (ROOT/'finalist.py').write_text(finalist)
        manifest['finalist_index']=idx
        (ROOT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
