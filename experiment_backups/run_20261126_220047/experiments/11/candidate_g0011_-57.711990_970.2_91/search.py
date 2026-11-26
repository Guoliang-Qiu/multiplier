"""Deterministic wide partial-product search; persistent monotonic deadline."""
import json
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CLOCK = HERE / 'search_clock.json'
if not CLOCK.exists():
    start = time.monotonic()
    deadline = start + 30 * 60
    CLOCK.write_text(json.dumps({'start_monotonic': start, 'deadline_monotonic': deadline, 'budget_seconds': 1800}, indent=2) + '\n')
else:
    clock = json.loads(CLOCK.read_text())
    start = clock['start_monotonic']
    deadline = clock['deadline_monotonic']


def remaining():
    return deadline - time.monotonic()


def check_deadline():
    if remaining() <= 0:
        raise TimeoutError('Wide search deadline reached; finalize completed trials')



# Everything below searches only the fixed external evaluator workload.
import importlib.util
import math
import random
import sys
import numpy as np

ROOT = HERE.parents[2]
SOLVER = ROOT.parent / 'open_question_solver'
sys.path.insert(0, str(SOLVER))
PARENT = HERE / 'parent.py'
STIMULUS = ROOT / 'stimulus.npy'
SEED = 110008
PARENT_SOURCE = PARENT.read_text()
PREFIX, old_stage = PARENT_SOURCE.split('    def _product_columns(self, a, b, c, d, zero, one):', 1)
_, SUFFIX = old_stage.split('\ndef build_circuit():', 1)
TRIALS = HERE / 'trials'
TRIALS.mkdir(exist_ok=True)
MANIFEST = HERE / 'manifest.json'


def load(path):
    spec = importlib.util.spec_from_file_location('wide_trial', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Candidate()


def make_source(deletions, corrections):
    """Original slot indices refer to the unmodified parent's pre-compression columns."""
    lines = ['    def _product_columns(self, a, b, c, d, zero, one):',
             '        """Delete original weighted slots and insert local Boolean corrections.',
             '        The inherited parent compressor and output assembly are unchanged.',
             '        """',
             '        columns = self._product_columns_before_compensation_previous(a, b, c, d, zero, one)',
             '        g_0, g_1 = columns[4][1], columns[4][2]',
             '        del columns[4][3]', '        del columns[4][2]', '        del columns[4][1]',
             '        g_4 = self._not(g_1)',
             "        g_5 = self._gate('OR', g_0, g_1)",
             "        g_6 = self._gate('OR', g_0, g_4)",
             '        columns[4].append(g_6)', '        columns[5].append(g_5)',
             '        # Freeze every original slot before reverse-order deletion.',
             '        original = [list(bucket) for bucket in columns]']
    for col, pos in sorted(deletions, reverse=True):
        lines.append(f'        del columns[{col}][{pos}]')
    for col, expr in corrections:
        lines.append(f'        columns[{col}].append({expr})')
    lines.append('        return columns')
    return PREFIX + '\n'.join(lines) + '\n\ndef build_circuit():' + SUFFIX


def setup():
    parent = load(PARENT)
    a,b,c,d,zero,one = parent.setup()
    cols = parent._product_columns(a,b,c,d,zero,one)
    slots = [(col,pos,node) for col,bucket in enumerate(cols) for pos,node in enumerate(bucket) if 4 <= col <= 10]
    samples = np.load(STIMULUS, mmap_mode='r')
    rng = np.random.default_rng(SEED)
    ix = np.sort(rng.choice(len(samples), size=16384, replace=False))
    cases = samples[ix].astype(np.int64)
    # Node evaluation is vectorized and uses the installed component truth table.
    values = np.empty((len(parent.nodes),len(cases)), dtype=np.bool_)
    for j,bus in enumerate((a,b,c,d)):
        for bit,node in enumerate(bus):
            values[node] = (cases[:,j] >> bit) & 1
    for node_id,node in enumerate(parent.nodes):
        typ = node.kind
        if typ == 'ZERO': values[node_id] = False
        elif typ == 'ONE': values[node_id] = True
        elif typ.startswith('IN_'): continue
        elif typ == 'NOT': values[node_id] = ~values[node.inputs[0]]
        elif typ == 'AND': values[node_id] = values[node.inputs[0]] & values[node.inputs[1]]
        elif typ == 'OR': values[node_id] = values[node.inputs[0]] | values[node.inputs[1]]
        elif typ == 'XOR': values[node_id] = values[node.inputs[0]] ^ values[node.inputs[1]]
        elif typ == 'MUX_XOR':
            p,q,r,s,e = (values[i] for i in node.inputs)
            values[node_id] = e ^ ((p & q) | (r & s))
        else: raise ValueError(typ)
    info = []
    for col,pos,node in slots:
        v = values[node]
        info.append({'slot':[col,pos], 'node':node, 'mean':float(v.mean()),
                     'weight_mean':float((1<<col)*v.mean()),'kind':parent.nodes[node].kind})
    (HERE / 'original_columns.json').write_text(json.dumps({'all_counts':[len(x) for x in cols],
        'slots':info, 'seed':SEED, 'sample_indices':ix.tolist()}, indent=2)+'\n')
    return slots, values, cases, parent


def rounded_evm(raw, cases):
    reference = (cases[:,0]*cases[:,1]+cases[:,2]*cases[:,3]).astype(np.float64)/128
    diff = np.floor(np.asarray(raw,dtype=np.float64)/128+0.5)-reference
    return float(20*np.log10(np.linalg.norm(diff)/np.linalg.norm(reference)))


def score_proxy(indices, slots, values, baseline):
    # Slot-weighted signed removal, variance/bias, quantization-boundary crossing,
    # and independent reachable-cone opportunity; this is solely a ranking proxy.
    weight = np.zeros(len(baseline),dtype=np.int32)
    nodes = set()
    for i in indices:
        col,pos,node = slots[i]
        weight += (1<<col)*values[node].astype(np.int32)
        nodes.add(node)
    raw = baseline-weight
    boundary = np.mean((baseline//128)!=(raw//128))
    centered = weight - np.median(weight)
    return (float(np.mean(centered**2))**.5 + abs(float(np.mean(weight)))*.2 +
            110*boundary - 7*len(nodes) - 2*len(indices))


def trial_write(number, deletions, corrections):
    folder = TRIALS / f'trial_{number:03d}'
    folder.mkdir(exist_ok=True)
    path = folder / 'candidate.py'
    path.write_text(make_source(deletions, corrections))
    return folder,path


def main():
    check_deadline()
    slots,values,cases,parent = setup()
    # The parent pre-compression columns are inspected before any compression.
    base = load(PARENT)._build_circuit()
    baseline = np.asarray(base.simulate_many(cases[:2048].tolist()), dtype=np.int64)
    prior = {'cost':base.gatecost().total,'slots':base.partial_product_count,
             'screen_evm':rounded_evm(baseline,cases[:2048])}
    print('parent',prior,'eligible slots',len(slots), 'remaining',remaining(),flush=True)
    manifest = {'seed':SEED,'start_monotonic':start,'deadline_monotonic':deadline,
                'parent':prior,'trials':[],'finished':False}
    MANIFEST.write_text(json.dumps(manifest,indent=2)+'\n')
    # A deterministic mixture of low contiguous, bias-balanced, sparse,
    # repeated-node and greedy/restarted wide deletions.
    rng = random.Random(SEED)
    slotmap = {(c,p):i for i,(c,p,n) in enumerate(slots)}
    weights = [(1<<c)*float(values[n].mean()) for c,p,n in slots]
    ordering = sorted(range(len(slots)),key=lambda i:(slots[i][0],weights[i]))
    pools = []
    for k in (1,2,3,4,6,8,10,12,16,20,24):
        pools.append(tuple(sorted(ordering[:k])))
        pools.append(tuple(sorted(sorted(range(len(slots)),key=lambda i: weights[i])[:k])))
    for node in dict.fromkeys(n for c,p,n in slots):
        group = tuple(i for i,(c,p,n) in enumerate(slots) if n == node)
        if len(group)>1: pools.append(group[:24])
    for attempt in range(220):
        if remaining() <= 0: break
        size = (2,3,4,6,8,12,16,20,24)[attempt%9]
        style = attempt%4
        if style==0:
            selected = rng.sample(range(len(slots)),min(size,len(slots)))
        elif style==1:
            start_col = rng.randrange(4,11)
            selected = sorted(range(len(slots)),key=lambda i:(abs(slots[i][0]-start_col), rng.random()))[:size]
        elif style==2:
            selected = rng.sample(ordering[:min(len(slots),35)],min(size,35))
        else:
            selected = rng.sample(range(len(slots)),min(size,len(slots)))
            for _ in range(3):
                if remaining() <= 0: break
                j=rng.randrange(len(selected))
                replacement=rng.randrange(len(slots))
                candidate=list(selected);candidate[j]=replacement
                if len(set(candidate))==len(candidate) and sum(weights[i] for i in candidate) < sum(weights[i] for i in selected):
                    selected=candidate
        pools.append(tuple(sorted(set(selected))))
    # Proxy evaluations use the fixed 2048-sample workload and original nodes.
    ranked=[]
    for pool in dict.fromkeys(pools):
        if remaining()<=0:break
        if not pool or len(pool)>24:continue
        rank=score_proxy(pool,slots,values[:,:2048],baseline)
        ranked.append((rank,pool))
    ranked.sort(key=lambda t:t[0])
    # Deliberately retain wide diverse patterns alongside low proxy scorers.
    chosen = list(ranked[:24])
    for size in (6,10,16,20,24):
        wide=[r for r in ranked if len(r[1])>=size]
        if wide: chosen.append(wide[0])
    observed=set()
    count=0
    for proxy,group in chosen:
        if remaining()<95 or count>=80:break
        if group in observed:continue
        observed.add(group)
        deletions=[slots[i][:2] for i in group]
        # Coordinate search over constants and retained semantic signals; conduct
        # full-circuit screening, never infer don't-cares from missing samples.
        correction_options=[[],[(7,'one')],[(8,'one')],[(9,'one')],[(10,'one')],
                            [(7,'original[7][0]')],[(8,'original[8][0]')]]
        best=None
        for corrections in correction_options:
            if remaining()<95 or count>=80:break
            folder,path=trial_write(count,deletions,corrections)
            try:
                obj=load(path)._build_circuit()
                cost=obj.gatecost().total
                raw=obj.simulate_many(cases[:2048].tolist())
                evm=rounded_evm(raw,cases[:2048])
                entry={'number':count,'deletions':deletions,'corrections':corrections,
                       'proxy':proxy,'screen_evm':evm,'cost':cost,'slots':obj.partial_product_count,
                       'path':str(path)}
                if best is None or (evm < best['screen_evm'] and cost<prior['cost']+10):best=entry
                manifest['trials'].append(entry)
                (folder/'metrics.json').write_text(json.dumps(entry,indent=2)+'\n')
                count+=1
            except Exception as exc:
                entry={'number':count,'error':repr(exc),'deletions':deletions,'corrections':corrections}
                manifest['trials'].append(entry);count+=1
            MANIFEST.write_text(json.dumps(manifest,indent=2)+'\n')
        if best and best['screen_evm']<-57.5 and remaining()>90:
            obj=load(Path(best['path']))._build_circuit()
            evm=rounded_evm(obj.simulate_many(cases[:16384].tolist()),cases[:16384])
            best['validation_evm']=evm
            (Path(best['path']).parent/'metrics.json').write_text(json.dumps(best,indent=2)+'\n')
            MANIFEST.write_text(json.dumps(manifest,indent=2)+'\n')
            print('validated', best['number'],len(deletions),best['cost'],evm,'remaining',int(remaining()),flush=True)
    manifest['finished']=True
    MANIFEST.write_text(json.dumps(manifest,indent=2)+'\n')
    print('completed trials',count,'remaining',remaining(),flush=True)


if __name__ == '__main__':
    main()
