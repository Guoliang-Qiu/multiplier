"""Deterministic wide partial-product search; deadline persists across invocations."""
import importlib.util
import json
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parents[2]
CLOCK = ROOT / 'deadline.json'
if CLOCK.exists():
    clock = json.loads(CLOCK.read_text())
else:
    start = time.monotonic()
    clock = {'start_monotonic': start, 'deadline_monotonic': start + 30 * 60, 'budget_seconds': 1800}
    CLOCK.write_text(json.dumps(clock, indent=2) + '\n')
deadline = clock['deadline_monotonic']

def remaining():
    return deadline - time.monotonic()

spec = importlib.util.spec_from_file_location('frozen_parent', ROOT / 'parent.py')
parent = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parent)

class Capture(parent.Candidate):
    def _compress_columns(self):
        self.original = [col.copy() for col in self._columns]
        super()._compress_columns()

base = Capture()._build_circuit()
slots = [(c, p, node) for c, col in enumerate(base.original[:11]) for p, node in enumerate(col)]

def node_vectors(circuit, samples):
    """Evaluate semantic node values (not a rewritten circuit) on fixed stimulus rows."""
    n = len(samples)
    values = [None] * len(circuit.nodes)
    for bus in range(4):
        for bit, node in enumerate(circuit.input_ids[bus*9:(bus+1)*9]):
            values[node] = ((samples[:, bus] >> bit) & 1).astype(np.uint8)
    zeros = np.zeros(n, dtype=np.uint8)
    ones = np.ones(n, dtype=np.uint8)
    for i, gate in enumerate(circuit.nodes):
        kind = gate.kind
        if values[i] is not None:
            continue
        ins = gate.inputs
        if kind == 'ZERO': values[i] = zeros
        elif kind == 'ONE': values[i] = ones
        elif kind == 'NOT': values[i] = 1 - values[ins[0]]
        elif kind == 'AND': values[i] = values[ins[0]] & values[ins[1]]
        elif kind == 'OR': values[i] = values[ins[0]] | values[ins[1]]
        elif kind == 'XOR': values[i] = values[ins[0]] ^ values[ins[1]]
        elif kind == 'MUX_XOR':
            a,b,c,d,e = (values[j] for j in ins)
            values[i] = e ^ ((a & b) | (c & d))
        else: raise ValueError(kind)
    return values

def raw_output(circ, samples):
    v = node_vectors(circ, samples)
    raw = sum(v[node].astype(np.int64) << bit for bit,node in enumerate(circ.output_ids))
    return np.where(raw & (1 << 18), raw - (1 << 19), raw)

samples = np.load(WORK / 'stimulus.npy', mmap_mode='r')
small = np.asarray(samples[::max(1,len(samples)//8192)][:8192], dtype=np.int64)
large = np.asarray(samples[::max(1,len(samples)//65536)][:65536], dtype=np.int64)
reference = (small[:,0]*small[:,1]+small[:,2]*small[:,3]).astype(np.float64)
vectors = node_vectors(base, small)
parent_raw = sum(vectors[node].astype(np.int64)<<bit for bit,node in enumerate(base.output_ids))
parent_raw = np.where(parent_raw & (1<<18),parent_raw-(1<<19),parent_raw)
removed = [(c,p) for c,p,node in slots]
slotvec = {(c,p): vectors[node].astype(np.int16)*(1<<c) for c,p,node in slots}
source = (ROOT/'parent.py').read_text()
assert source.count('        return all_columns\n') == 1

# Reachability-cone proxy: give slots with unique nodes higher value and prefer
# lower weight errors that do not cross a Q4.7 rounding boundary.
frequency = {}
for c,p,node in slots:
    frequency[node] = frequency.get(node,0)+1


def approximate_score(chosen, correction=()):
    delta = -sum((slotvec[s] for s in chosen), np.zeros(len(small), dtype=np.int32))
    for col, value in correction:
        delta = delta + (vectors[value].astype(np.int32)<<col)
    residual = (reference - np.floor((parent_raw+delta)/128+0.5)*128)/128
    error = np.mean(residual*residual)
    bias = np.mean(delta)
    crossings = np.count_nonzero((parent_raw+64)//128 != (parent_raw+delta+64)//128)
    cone = sum(1/frequency[base.original[c][p]] for c,p in chosen)
    proxy = error + 0.000012*len(correction) - 0.000005*cone + 0.00000001*abs(bias) + crossings/len(small)*0.000004
    return float(proxy), float(error), float(bias), int(crossings)


def make_class(chosen, correction):
    class Trial(parent.Candidate):
        def _product_columns(self, a,b,c,d,zero,one):
            columns = super()._product_columns(a,b,c,d,zero,one)
            for c,p in sorted(chosen,reverse=True):
                del columns[c][p]
            for col, node in correction:
                columns[col].append(node if isinstance(node,int) else (one if node == 'one' else zero))
            return columns
    return Trial


def rendered(chosen, correction):
    lines = ["        # Delete original pre-compression slots; reverse positions preserve identities."]
    for c,p in sorted(chosen,reverse=True):
        lines.append(f'        del all_columns[{c}][{p}]')
    for col, expr in correction:
        lines.append(f'        all_columns[{col}].append({expr})')
    return source.replace('        return all_columns\n', '\n'.join(lines)+'\n        return all_columns\n')



def full_metrics(circ, data):
    raw = raw_output(circ, data)
    exact = (data[:,0]*data[:,1]+data[:,2]*data[:,3]).astype(np.float64)/128
    residual = exact - np.floor(raw/128+0.5)
    evm = float(20*np.log10(np.sqrt(np.mean(residual**2)/np.mean(exact**2))))
    return {'evm_db':evm, 'rmse':float(np.sqrt(np.mean(residual**2))),
            'bias':float(np.mean(residual)), 'max_abs_error':float(np.max(np.abs(residual)))}


def optimize_comp(chosen, limit=3):
    """Coordinate-descent/stump action selection from shared retained semantic bits."""
    candidates = [('one',vectors[base._one].astype(np.int32),0)]
    retained = [(c,p,node) for c,p,node in slots if (c,p) not in chosen and c<=10]
    seen = {base._one,base._zero}
    for c,p,node in retained:
        if node not in seen:
            seen.add(node)
            candidates.append(((c,p),vectors[node].astype(np.int32),1/frequency[node]))
    for bus,name in enumerate('abcd'):
        for bit in range(5):
            node=base.input_ids[bus*9+bit]
            if node not in seen:
                seen.add(node)
                candidates.append(((name,bit),vectors[node].astype(np.int32),0))
    delta = -sum((slotvec[s] for s in chosen),np.zeros(len(small),dtype=np.int32))
    selected=[]
    def score(d, complexity):
        residual = reference/128 - np.floor((parent_raw+d)/128+0.5)
        return float(np.mean(residual**2)+complexity*0.000007)
    best = score(delta,0)
    for _ in range(limit):
        if remaining()<80: break
        choice=None
        for col in range(2,11):
            for identity,vec,fanin in candidates:
                if identity != 'one' and isinstance(identity[0],str) and col > 8: continue
                if (col,identity) in selected: continue
                new = score(delta + (vec<<col), len(selected)+1+fanin)
                if new < best-1e-8:
                    best,choice=new,(col,identity,vec)
        if choice is None: break
        col,identity,vec=choice
        selected.append((col,identity))
        delta=delta+(vec<<col)
    return selected,best


def to_source(chosen, compensation):
    # Resolve observations before deleting originals: no post-build rewriting.
    obs = sorted({item for col,item in compensation if isinstance(item,tuple) and isinstance(item[0],int)})
    lines=['        # Retain shared pre-compression observations before slot removal.']
    for c,p in obs:
        lines.append(f'        observation_{c}_{p} = all_columns[{c}][{p}]')
    lines.append('        # Delete original (column, position) pairs in descending order.')
    for c,p in sorted(chosen,reverse=True): lines.append(f'        del all_columns[{c}][{p}]')
    for col,item in compensation:
        if item == 'one': expr='one'
        elif isinstance(item[0],int): expr=f'observation_{item[0]}_{item[1]}'
        else: expr=f'{item[0]}[{item[1]}]'
        lines.append(f'        all_columns[{col}].append({expr})')
    return source.replace('        return all_columns\n','\n'.join(lines)+'\n        return all_columns\n')


def import_trial(path, index):
    spec=importlib.util.spec_from_file_location('trial_'+str(index),path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build_circuit()


def population():
    records=json.loads((WORK/'generations/pareto_archive/archive.json').read_text())['records']
    pts=[r['objectives'] for r in records]
    for filename in (WORK/'generations/14').glob('candidate*.json'):
        try: pts.append(json.loads(filename.read_text())['objectives'])
        except (KeyError,ValueError): pass
    for filename in (WORK/'generations/15').glob('candidate*.json'):
        try: pts.append(json.loads(filename.read_text())['objectives'])
        except (KeyError,ValueError): pass
    return [p for p in pts if isinstance(p,list) and len(p)==3]


def nondominated(point, pts):
    return not any(all(x<=y+1e-9 for x,y in zip(other,point)) for other in pts)


def run_search():
    rng=np.random.default_rng(150008)
    manifest={'clock':clock,'seed':150008,'parent':{'gate_cost':1037,'evm_db':-58.31559376435905,
              'partial_product_count':97},'population_objectives':population(), 'trials':[],
              'best':None,'finished':False}
    manifest_path=ROOT/'manifest.json'
    pool=[(c,p) for c,p,node in slots if c>=3 and node not in (base._zero,base._one)]
    ranked=sorted(pool,key=lambda s: (approximate_score([s])[0],s))
    print('ranked single deletions',[(s,round(approximate_score([s])[0],6)) for s in ranked[:16]],flush=True)
    # Seeded greedy, beam expansions, contiguous and sparse groups, then random restarts.
    proposals=[]
    for s in ranked[:24]: proposals.append((s,))
    for depth in (2,3,4,6,8,12,16,20,24):
        if remaining()<100: break
        beam=[()]
        for iteration in range(depth):
            if remaining()<100: break
            options=[]
            for state in beam:
                choices=ranked[:32] if iteration<4 else ranked[:40]
                for s in choices:
                    if s not in state:
                        nxt=tuple(sorted(state+(s,)))
                        options.append((approximate_score(nxt)[0],nxt))
            beam=[state for _,state in sorted(options,key=lambda x:(x[0],x[1]))[:5]]
        proposals.extend(beam)
    for c in range(3,11):
        local=[s for s in pool if s[0]==c]
        for length in (2,3,5,8):
            proposals.append(tuple(local[:length]))
    for length in (4,8,12,16,20,24):
        if remaining()<100: break
        for restart in range(8):
            chosen=set(rng.choice(len(pool),min(length,len(pool)),replace=False).tolist())
            state=tuple(sorted(pool[i] for i in chosen))
            for _ in range(4):
                if remaining()<100:break
                neighbor=[state]
                for j in range(12):
                    k=int(rng.integers(len(state))); substitute=pool[int(rng.integers(len(pool)))]
                    neighbor.append(tuple(sorted(set(state[:k]+state[k+1:]+(substitute,)))))
                state=min(neighbor,key=lambda x:approximate_score(x)[0])
            proposals.append(state)
    proposals=list(dict.fromkeys(p for p in proposals if p and len(p)<=24))
    # Different widths survive proxy ranking, avoiding a single greedy basin.
    staged=[]
    for width in (1,2,3,4,5,6,8,12,16,20,24):
        group=sorted((p for p in proposals if (len(p)==width if width<5 else width-2<=len(p)<=width)),
                     key=lambda p:approximate_score(p)[0])
        staged.extend(group[:min(7,max(2,80//11))])
    staged=list(dict.fromkeys(staged))[:80]
    for index,chosen in enumerate(staged):
        if remaining()<85: break
        comp,proxy=optimize_comp(chosen,limit=3)
        trialdir=ROOT/'trials'/f'{index:03d}'
        trialdir.mkdir(parents=True,exist_ok=True)
        path=trialdir/'candidate.py'
        path.write_text(to_source(chosen,comp))
        record={'index':index,'deletions':chosen,'compensation':comp,'proxy':proxy,
                'uncorrected_proxy':approximate_score(chosen),'path':str(path)}
        try:
            circ=import_trial(path,index)
            record['gate_cost']=circ.gatecost().total
            record['partial_product_count']=circ.partial_product_count
            record['screen']=full_metrics(circ,small)
            if record['screen']['evm_db'] < -57.0 and remaining()>65:
                record['validation']=full_metrics(circ,large)
            if record.get('validation',{}).get('evm_db',0)<-57.55 and remaining()>65:
                # Full configured workload only for plausible complete-population contenders.
                record['complete']=full_metrics(circ,np.asarray(samples,dtype=np.int64))
                point=[record['gate_cost'],record['complete']['evm_db'],record['partial_product_count']]
                record['nondominated']=nondominated(point,manifest['population_objectives'])
                if point[1]<-57.6 and record['nondominated']:
                    best=manifest['best']
                    if best is None or point[0]<best['objectives'][0] or (point[0]==best['objectives'][0] and point[1]<best['objectives'][1]):
                        manifest['best']={'index':index,'path':str(path),'objectives':point}
        except Exception as error:
            record['error']=repr(error)
        manifest['trials'].append(record)
        manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
        print(json.dumps({'trial':index,'size':len(chosen),'comp':comp,'cost':record.get('gate_cost'),
                          'screen':record.get('screen',{}).get('evm_db'),
                          'complete':record.get('complete',{}).get('evm_db'),
                          'best':manifest['best'],'remaining':remaining()}),flush=True)
    manifest['finished']=True
    manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')


def run_remaining():
    manifest_path=ROOT/'manifest.json'
    manifest=json.loads(manifest_path.read_text())
    count=len(manifest['trials'])
    assert count<=80
    pairs=[(c,p) for c,p,node in slots if 3<=c<=6 and node not in (base._zero,base._one)]
    choices=[((2,0),),((2,1),),((2,0),(2,1))]
    choices += [tuple(sorted(((2,p),s))) for p in (0,1) for s in pairs if s[0] <=4]
    choices += [tuple(sorted(((2,p),)+tuple(sorted(group)))) for p in (0,1)
                for group in [((3,0),(3,1)),((3,0),(3,2)),((3,1),(3,2)),((4,2),(4,5))]]
    choices += [((3,0),(3,1),(3,2)),((3,0),(4,2)),((3,0),(4,5)),((3,1),(4,2)),((3,1),(4,5))]
    choices=list(dict.fromkeys(choices))
    # Early low-column trials are most faithful to the Q4.7 rounding boundary.
    choices=sorted(choices,key=lambda p:(len(p),approximate_score(p)[0]))
    for chosen in choices:
        if len(manifest['trials']) >=80 or remaining()<85:break
        if any(sorted(map(tuple,r['deletions']))==list(chosen) for r in manifest['trials']):continue
        index=len(manifest['trials'])
        comp,proxy=optimize_comp(chosen,limit=5)
        trialdir=ROOT/'trials'/f'{index:03d}'
        trialdir.mkdir(parents=True,exist_ok=True)
        path=trialdir/'candidate.py'
        path.write_text(to_source(chosen,comp))
        record={'index':index,'deletions':chosen,'compensation':comp,'proxy':proxy,
                'uncorrected_proxy':approximate_score(chosen),'path':str(path)}
        try:
            circ=import_trial(path,index)
            record['gate_cost']=circ.gatecost().total
            record['partial_product_count']=circ.partial_product_count
            record['screen']=full_metrics(circ,small)
            if record['screen']['evm_db']<-57.0 and remaining()>65:
                record['validation']=full_metrics(circ,large)
            if record.get('validation',{}).get('evm_db',0)<-57.55 and remaining()>65:
                record['complete']=full_metrics(circ,np.asarray(samples,dtype=np.int64))
                point=[record['gate_cost'],record['complete']['evm_db'],record['partial_product_count']]
                record['nondominated']=nondominated(point,manifest['population_objectives'])
                if point[1]<-57.6 and record['nondominated']:
                    best=manifest['best']
                    if best is None or point[0]<best['objectives'][0]:
                        manifest['best']={'index':index,'path':str(path),'objectives':point}
        except Exception as error:record['error']=repr(error)
        manifest['trials'].append(record)
        manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
        print(json.dumps({'trial':index,'deletions':chosen,'compensation':comp,
                          'cost':record.get('gate_cost'),'evm':record.get('complete',record.get('screen',{})).get('evm_db'),
                          'best':manifest['best'],'remaining':remaining()}),flush=True)

