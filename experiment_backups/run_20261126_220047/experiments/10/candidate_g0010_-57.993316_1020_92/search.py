"""Bounded deterministic wide partial-product mutation on the fixed workload.

All candidate sources are standalone; only _product_columns differs from the frozen parent.
The proxy is a prioritization heuristic, never a substitute for complete evaluation.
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

HERE = Path(__file__).resolve().parent
STATE = HERE / 'search_clock.json'
if STATE.exists():
    clock = json.loads(STATE.read_text())
else:
    start = time.monotonic()
    clock = {'start': start, 'deadline': start + 30 * 60, 'wall_start': time.time(), 'budget_seconds': 1800, 'seed': 1002}
    STATE.write_text(json.dumps(clock, indent=2) + '\n')

def remaining():
    return clock['deadline'] - time.monotonic()

ROOT = HERE.parents[2]
PARENT = HERE / 'parent.py'
HEAD = PARENT.read_text().split('    def _product_columns(self, a, b, c, d, zero, one):')[0]
ORIGINAL = PARENT.read_text()
BASE_REMOVE = {(3, 0), (3, 1), (4, 1)}
STIMULUS = ROOT / 'stimulus.npy'
BASE_OBS = 'self._xor(self._and(d[1], self._or(d[0], self._not(c[2]))), self._and(d[0], c[3]))'
SEED = clock['seed']
RNG = random.Random(SEED)

def source(deletions, extra=()):
    assert len(deletions) <= 24 and len(extra) <= 6
    all_deleted = sorted(BASE_REMOVE | set(deletions), reverse=True)
    lines = ['    def _product_columns(self, a, b, c, d, zero, one):',
             '        """Prune original weighted Booth slots and insert local correction bits.',
             '        Compression and output assembly retain their original implementations.',
             '        """',
             '        columns = self._product_columns_before_compensation(a, b, c, d, zero, one)']
    for col, pos in all_deleted:
        lines.append(f'        del columns[{col}][{pos}]')
    lines += ['        columns[4].append(one)']
    for col, expr in extra:
        lines.append(f'        columns[{col}].append({expr})')
    lines += ['        return columns', '', 'def build_circuit():', '    return Candidate()._build_circuit()', '']
    return HEAD + '\n'.join(lines)

def load(path):
    spec = importlib.util.spec_from_file_location('trial_wide', str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def quick_metrics(circuit, samples):
    a,b,c,d = samples.T
    raws = np.asarray(circuit.simulate_many(samples.tolist()), dtype=np.int64)
    reference = (a*b+c*d).astype(np.float64)/128
    error = reference - np.floor(raws/128+0.5)
    denominator = np.dot(reference, reference)
    evm = 10*math.log10(float(np.dot(error,error)/denominator))
    return {'evm_db':evm,'mae':float(np.mean(abs(error))), 'raw':raws}

def trial(deletions, extra, ident, samples, baseline, archive, manifest):
    if remaining() < 100 or len(manifest['trials']) >= 80:
        return None
    directory = HERE / 'trials' / f'{ident:03d}'
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / 'candidate.py'
    target.write_text(source(deletions, extra))
    try:
        circuit = load(target).build_circuit()
        circuit.validate()
        cost = float(circuit.gatecost().total)
        count = circuit.partial_product_count
        metrics = quick_metrics(circuit, samples)
        evm = metrics['evm_db']
        record = {'id':ident,'deletions':sorted(deletions),'compensation':extra,
                  'cost':cost,'slots':count,'screen_evm':evm,'stage':'screen',
                  'proxy':manifest['proxy'].get(str(sorted(deletions)),None)}
        manifest['trials'].append(record)
        (directory / 'screen.json').write_text(json.dumps(record,indent=2)+'\n')
        if evm < -57.55 and (cost < baseline[0] or count < baseline[2]):
            valid = quick_metrics(circuit, manifest['validation'])
            record['validation_evm'] = valid['evm_db']
            record['stage'] = 'validation'
            if valid['evm_db'] < -57.58:
                record['stage'] = 'shortlist'
                manifest['shortlist'].append(record)
        (HERE / 'manifest.json').write_text(json.dumps({k:v for k,v in manifest.items() if k not in ('validation',)}, indent=2)+'\n')
        return record
    except Exception as exc:
        record = {'id':ident,'deletions':sorted(deletions),'compensation':extra,'error':repr(exc)}
        manifest['trials'].append(record)
        (HERE / 'manifest.json').write_text(json.dumps({k:v for k,v in manifest.items() if k not in ('validation',)}, indent=2)+'\n')
        return record

def simulate_semantics(circuit, samples):
    """Vectorized observation of existing nodes, not a circuit rewrite."""
    n = len(samples)
    values = [None]*len(circuit.nodes)
    for i,node in enumerate(circuit.nodes):
        if node.kind == 'ZERO': values[i] = np.zeros(n,dtype=np.uint8)
        elif node.kind == 'ONE': values[i] = np.ones(n,dtype=np.uint8)
    for bus in range(4):
        for bit in range(9):
            values[circuit.input_ids[9*bus+bit]] = ((samples[:,bus] >> bit)&1).astype(np.uint8)
    for i,node in enumerate(circuit.nodes):
        if values[i] is not None: continue
        v = [values[j] for j in node.inputs]
        if node.kind == 'AND': values[i] = v[0]&v[1]
        elif node.kind == 'OR': values[i] = v[0]|v[1]
        elif node.kind == 'XOR': values[i] = v[0]^v[1]
        elif node.kind == 'NOT': values[i] = v[0]^1
        elif node.kind == 'MUX_XOR': values[i] = v[4]^((v[0]&v[1])|(v[2]&v[3]))
        else: raise ValueError(node.kind)
    return values

def main():
    if remaining() < 130: print('deadline passed; no new trials'); return
    os.environ.setdefault('PYTHONPATH','/home/guoliang/open_question_solver')
    samples = np.load(STIMULUS,allow_pickle=False).astype(np.int64)
    assert samples.shape[1] == 4
    # Two fixed, deterministic slices from the authoritative file, not replacement stimuli.
    screen = samples[::257][:4096]
    validation = samples[::31][:32768]
    parent = load(PARENT).Candidate()
    a,b,c,d,z,o = parent.setup()
    columns = parent._product_columns_before_compensation(a,b,c,d,z,o)
    options = [(col,pos) for col in range(3,11) for pos in range(len(columns[col]))
               if (col,pos) not in BASE_REMOVE and columns[col][pos] != o]
    observe = simulate_semantics(parent,screen)
    weights = {slot:(2**slot[0])*observe[columns[slot[0]][slot[1]]].astype(np.float64)
             for slot in options}
    rank = sorted(options,key=lambda s: (float(np.mean(weights[s]))*.2+float(np.std(weights[s])))/128 + .003*s[0])
    archive_records = json.loads((ROOT/'generations/pareto_archive/archive.json').read_text())['records']
    archive = [tuple(r['objectives']) for r in archive_records]
    baseline = (1020.,-57.99331559074916,92)
    manifest = {'clock':clock,'parent':{'objectives':baseline,'base_deleted':sorted(BASE_REMOVE)},
                'original_columns':{str(i):[int(v) for v in col] for i,col in enumerate(columns)},
                'population_objectives':archive,'seed':SEED,'trials':[],'shortlist':[],
                'proxy':{},'screen_stride':257,'validation_stride':31,'workload':str(STIMULUS),
                'strategy':'seeded greedy expansion, backward pruning, beam and random-restart hill climbing; score signed weighted residual, quantization crossings, cost and complexity',
                'validation':validation}
    def proxy(group):
        if remaining() < 110: return 1e9
        weighted = sum((weights[s] for s in group),np.zeros(len(screen),dtype=np.float64))
        residual = float(np.mean(weighted))
        variance = float(np.std(weighted))
        boundary = float(np.mean(np.abs((weighted+64)//128)))
        cone = sum(1/(1+s[0]) for s in group)
        value = (abs(residual)*.5+variance*.7+boundary*16)/128 - .6*len(group)-.02*cone
        manifest['proxy'][str(sorted(group))] = round(value,6)
        return value
    groups=[]
    # Progressively broaden and diversify: contiguous, sparse, repeated-node and bias-ranked.
    for size in (1,2,3,4,5,6,8,10,12,16,20,24):
        if remaining() < 110: break
        groups.extend([tuple(rank[:size]), tuple(rank[::2][:size]),tuple(rank[1::2][:size])])
        for col in range(3,11):
            colslots = [s for s in options if s[0] in (col,col+1)]
            if len(colslots)>=size:
                groups.append(tuple(sorted(colslots,key=lambda s: float(np.mean(weights[s])))[:size]))
        # Deterministic beam search with backtracking and randomized restarts.
        beam=[(tuple(),0.)]
        for step in range(size):
            if remaining() < 110: break
            expanded=[]
            for group,_ in beam:
                sampled = rank[:min(len(rank),size+20)] + RNG.sample(options,min(12,len(options)))
                for slot in sampled:
                    if slot not in group:
                        add=tuple(sorted(group+(slot,)))
                        expanded.append((add,proxy(add)))
            beam=sorted(set(expanded),key=lambda pair:pair[1])[:4]
        groups.extend([g for g,_ in beam])
        for _ in range(3):
            if remaining() < 110: break
            group=tuple(sorted(RNG.sample(options,size)))
            for _ in range(12):
                if remaining() < 110: break
                candidate=tuple(sorted(set(group)-{RNG.choice(group)}|{RNG.choice(options)}))
                if len(candidate)==size and proxy(candidate)<proxy(group):group=candidate
            groups.append(group)
    groups=sorted(set(groups),key=lambda g:(len(g)//3,proxy(g)))
    # Parent baseline is checked against generated source before any new trial.
    basefile = HERE/'baseline_regenerated.py'
    basefile.write_text(source([]))
    base=load(basefile).build_circuit()
    assert base.gatecost().total==1020 and base.partial_product_count==92
    assert np.array_equal(quick_metrics(base,screen)['raw'],quick_metrics(load(PARENT).build_circuit(),screen)['raw'])
    manifest['baseline_graph_sample_equivalent']=True
    ident=0
    seen=set()
    for group in groups:
        if remaining()<110 or ident>=80:break
        group=tuple(sorted(group))
        if group in seen:continue
        seen.add(group)
        # Fast compensation: nearest constant action after evaluating weighted residual.
        weighted=sum((weights[s] for s in group),np.zeros(len(screen),dtype=np.float64))
        bias=float(np.mean(weighted))
        # At most six new bits; nonconsecutive columns permitted, each real slot counted.
        actions=[]
        for j in range(3,11):
            if (int(round(bias))>>j)&1:actions.append((j,'one'))
        actions=actions[:6]
        result=trial(group,actions,ident,screen,baseline,archive,manifest)
        ident+=1
        if result and result.get('stage')=='shortlist':
            print('shortlist',result,flush=True)
    manifest.pop('validation')
    manifest['remaining_at_search_end']=remaining()
    (HERE/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('search complete',ident,'shortlisted',len(manifest['shortlist']),'remaining',remaining(),flush=True)

if __name__ == '__main__':main()
