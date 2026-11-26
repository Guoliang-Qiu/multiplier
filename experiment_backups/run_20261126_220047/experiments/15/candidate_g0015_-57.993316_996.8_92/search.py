"""Deterministic bounded wide partial-product search; monotonic deadline persists.

All slot indices address the parent pre-compression columns. Only product-stage
mutations are emitted; the inherited compressor and output assembly stay intact.
"""
import importlib.util
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CLOCK = HERE / 'search_clock.json'
if CLOCK.exists():
    clock = json.loads(CLOCK.read_text())
else:
    start = time.monotonic()
    clock = {'start': start, 'deadline': start + 30 * 60, 'seed': 150005}
    CLOCK.write_text(json.dumps(clock, indent=2) + '\n')
START, DEADLINE = clock['start'], clock['deadline']
SEED = clock['seed']
PARENT = HERE / 'parent.py'
ARCHIVE = ROOT / 'generations/pareto_archive/archive.json'
STIMULUS = ROOT / 'stimulus.npy'
ENV = dict(os.environ, PYTHONPATH='/home/guoliang/open_question_solver:' + os.environ.get('PYTHONPATH', ''))
sys.path.insert(0, '/home/guoliang/open_question_solver')

def time_left():
    return DEADLINE - time.monotonic()

def load(path):
    spec = importlib.util.spec_from_file_location('trial_candidate', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def emit(deletions, compensation):
    """Preserve original parent source except its product-stage mutation body."""
    source = PARENT.read_text()
    start = source.index('    def _product_columns(self, a, b, c, d, zero, one):')
    stop = source.index('\ndef build_circuit():', start)
    body = '''    def _product_columns(self, a, b, c, d, zero, one):
        """Delete parent original slots, then insert explicit local compensation.

        This is only pre-compression construction; the original compressor and
        output implementations are retained unmodified.
        """
        columns = self._product_columns_before_compensation(a, b, c, d, zero, one)
        del columns[3][1]
        del columns[3][0]
        columns[4].append(self._mux_xor(d[1], d[0], d[1],
                                        self._not(c[2]), self._and(d[0], c[3])))
        del columns[4][6]
        columns[4].append(one)
        del columns[4][1]
        columns[4].append(zero)
        del columns[4][6]
        # Every index below is in the parent layout, sorted in reverse per column.
'''
    for col, pos in sorted(deletions, reverse=True):
        body += f'        del columns[{col}][{pos}]\n'
    for col, expression in compensation:
        body += f'        columns[{col}].append({expression})\n'
    body += '        return columns\n'
    return source[:start] + body + source[stop:]

def node_values(circuit, samples):
    """Evaluate retained semantic signals on a fixed subset, never infer don't-cares."""
    n = len(samples)
    values = [None] * len(circuit.nodes)
    for bus in range(4):
        for bit in range(9):
            values[circuit.input_ids[9 * bus + bit]] = ((samples[:, bus] >> bit) & 1).astype(np.int8)
    for index, node in enumerate(circuit.nodes):
        if values[index] is not None:
            continue
        kind = node.kind
        x = [values[i] for i in node.inputs]
        if kind == 'ZERO': values[index] = np.zeros(n, dtype=np.int8)
        elif kind == 'ONE': values[index] = np.ones(n, dtype=np.int8)
        elif kind == 'NOT': values[index] = 1 - x[0]
        elif kind == 'AND': values[index] = x[0] & x[1]
        elif kind == 'OR': values[index] = x[0] | x[1]
        elif kind == 'XOR': values[index] = x[0] ^ x[1]
        elif kind == 'MUX_XOR': values[index] = x[4] ^ ((x[0] & x[1]) | (x[2] & x[3]))
        else: raise ValueError(kind)
    return values

def metrics(raw, samples):
    ref = (samples[:, 0].astype(np.int64)*samples[:, 1] + samples[:, 2].astype(np.int64)*samples[:, 3]) / 128.
    err = ref - np.floor(raw / 128. + .5)
    return float(20 * np.log10(np.linalg.norm(err) / np.linalg.norm(ref)))

def run():
    rng = random.Random(SEED)
    samples = np.load(STIMULUS, mmap_mode='r')
    short = np.asarray(samples[::max(1, len(samples)//4096)][:4096], dtype=np.int64)
    medium = np.asarray(samples[::max(1, len(samples)//32768)][:32768], dtype=np.int64)
    parent = load(PARENT).build_circuit()
    bare = load(PARENT).Candidate()
    a,b,c,d,z,o = bare.setup()
    columns = bare._product_columns(a,b,c,d,z,o)
    signals = node_values(bare, short)
    slots = [(col, pos) for col in range(4,11) for pos,node in enumerate(columns[col]) if node not in (z,o)]
    contributions = {slot: (signals[columns[slot[0]][slot[1]]].astype(np.int64) << slot[0]) for slot in slots}
    parent_raw = np.array(parent.simulate_many(short.tolist()), dtype=np.int64)
    reference = short[:,0]*short[:,1] + short[:,2]*short[:,3]
    # Candidate observations are cheap retained signals and shared input predicates.
    features = [('one', np.ones(len(short),dtype=np.int64), 'one', 0.)]
    for bus,name in enumerate('abcd'):
        for bit in range(6):
            features.append((f'{name}{bit}', ((short[:,bus]>>bit)&1).astype(np.int64),f'{name}[{bit}]',0.))
    for col,pos in slots:
        if col <= 9:
            features.append((f'slot_{col}_{pos}',contributions[col,pos] >> col,
                             f'columns[{col}][{pos}]',0.))
    for bus1,name1,bus2,name2 in [(0,'a',1,'b'),(2,'c',3,'d')]:
        for bit1,bit2 in [(0,0),(1,1),(2,2),(3,3),(0,1),(1,0)]:
            v= ((short[:,bus1]>>bit1)&1) & ((short[:,bus2]>>bit2)&1)
            features.append((f'and_{name1}{bit1}_{name2}{bit2}',v.astype(np.int64),
                             f'self._and({name1}[{bit1}], {name2}[{bit2}])',1.))
    # Proxy rounds on exactly the evaluator's output boundary; circuit checks
    # below, not this arithmetic proxy, determine all reported results.
    def proxy(deletion, comp=()):
        correction = sum((contributions[s] for s in deletion),np.zeros(len(short),np.int64))
        added = sum((v << col for col,(_,v,_,_) in comp),np.zeros(len(short),np.int64))
        raw = parent_raw - correction + added
        rounded = np.floor(raw / 128. + .5)
        residual = reference / 128. - rounded
        bias = float(np.mean(residual))
        variance = float(np.var(residual))
        crossings = float(np.count_nonzero(np.floor(parent_raw/128. + .5) != rounded))/len(short)
        return float(np.mean(residual*residual) + 0.0002*len(comp) +
                     0.00003*sum(f[3] for _,f in comp)), bias, variance, crossings
    # Seeded greedy, backward moves, width-limited beam, and random restarts.
    seeds = [[s] for s in sorted(slots, key=lambda s: (s[0],-float(np.mean(contributions[s]))))[:18]]
    seeds += [[s for s in slots if s[0] == col][:min(3, len([s for s in slots if s[0] == col]))] for col in range(4,8)]
    seeds += [[s for s in slots if s[0] in (4,5,6)][:k] for k in (4,8,12)]
    for _ in range(20):
        group = rng.sample(slots, rng.randint(2, min(24,len(slots))))
        seeds.append(group)
    beam = {tuple(sorted(set(s))) for s in seeds if s}
    for size in (2,3,4,6,8,12,16,20,24):
        if time_left() < 90: break
        grown=set()
        for prior in sorted(beam, key=lambda s:(proxy(s)[0],s))[:14]:
            for slot in rng.sample(slots,min(len(slots),16)):
                new=tuple(sorted(set(prior+(slot,))))
                if len(new)<=size: grown.add(new)
            if len(prior)>2:
                for slot in rng.sample(list(prior),min(3,len(prior))):
                    grown.add(tuple(s for s in prior if s != slot))
        beam = set(sorted(beam|grown,key=lambda s:(proxy(s)[0]-.00013*len(s),s))[:28])
    ranked = sorted(beam|{tuple(sorted(set(s))) for s in seeds},key=lambda s:(proxy(s)[0]-.00013*len(s),s))
    # Include deliberate widely different patterns and progressively larger sets.
    ranked += [tuple(sorted(s for s in slots if s[0] in range(4,limit)))[:24] for limit in (6,7,8,9,10)]
    archive = json.loads(ARCHIVE.read_text())['records']
    population=[tuple(r['objectives']) for r in archive]
    for path in (ROOT/'generations/14').glob('*.json'):
        record=json.loads(path.read_text())
        if 'objectives' in record: population.append(tuple(record['objectives']))
    manifest={'seed':SEED,'start':START,'deadline':DEADLINE,
              'parent':{'gate_cost':996.8,'evm_db':-57.99331559074916,'partial_product_count':92},
              'population_objectives':population,'original_slots':[(c,p,bare.nodes[columns[c][p]].kind) for c,p in slots],
              'trials':[],'winner':None}
    best=None
    tried=set()
    for deletion in ranked:
        deletion=tuple(sorted(deletion))
        if not deletion or deletion in tried or len(tried)>=80 or time_left()<95: break
        tried.add(deletion)
        baseline=proxy(deletion)
        # Fit successive 1-3 weighted positive corrections using fixed workload.
        choices=[]
        for col in (4,5,6,7,8,9,10):
            for feature in features:
                if feature[0].startswith('slot_'):
                    loc=tuple(map(int,feature[0].split('_')[1:]))
                    if loc in deletion: continue
                if feature[0]=='one' and col>8: continue
                choices.append((col,feature))
        chosen=[]
        best_score=baseline[0]
        for _ in range(3):
            if time_left()<95: break
            prospects=sorted(((proxy(deletion,chosen+[option])[0],option) for option in choices
                             if option not in chosen), key=lambda x:x[0])
            if prospects and prospects[0][0]<best_score-0.00003:
                best_score,option=prospects[0]
                chosen.append(option)
            else:break
        configs=[chosen,chosen[:1],[]] if chosen else [[]]
        for config in configs:
            if len(tried)>=80 or time_left()<95:break
            if config is not chosen:
                if len(tried)>=80:break
            trialnum=len(manifest['trials'])
            path=HERE/f'trial_{trialnum:03d}'
            path.mkdir(exist_ok=True)
            source=path/'candidate.py'
            source.write_text(emit(deletion,[(col,f[2]) for col,f in config]))
            module=load(source)
            circuit=module.build_circuit()
            cost=circuit.gatecost().total
            count=circuit.partial_product_count
            short_evm=metrics(np.array(circuit.simulate_many(short.tolist())),short)
            row={'source':str(source),'deletions':deletion,'observations':[f[0] for _,f in config],
                 'compensation':[(col,f[2]) for col,f in config], 'proxy':proxy(deletion,config),
                 'short_evm_db':short_evm,'gate_cost':cost,'partial_product_count':count}
            if short_evm < -57.48 and time_left()>90:
                row['medium_evm_db']=metrics(np.array(circuit.simulate_many(medium.tolist())),medium)
            if row.get('medium_evm_db',0)<-57.58 and time_left()>80:
                full=subprocess.run([sys.executable,str(ROOT/'eval.py'),str(source),'--stimulus-file',str(STIMULUS)],
                                    env=ENV,capture_output=True,text=True,timeout=min(65,max(40,time_left()-15)))
                if full.returncode == 0:
                    row['full']=json.loads(full.stdout)
                    v=(cost,row['full']['evm_db'],count)
                    eligible=v[1]<-57.6 and not any(all(x<=y for x,y in zip(p,v)) for p in population)
                    row['eligible']=eligible
                    if eligible and (best is None or (v[2],v[0],v[1])<(best[0][2],best[0][0],best[0][1])):
                        best=(v,str(source))
                        manifest['winner']={'objectives':v,'source':str(source)}
                else:row['full_failure']=full.stderr
            manifest['trials'].append(row)
            (path/'record.json').write_text(json.dumps(row,indent=2)+'\n')
            (HERE/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
            print('trial',trialnum,'deletions',len(deletion),'comp',len(config),'short',round(short_evm,4),
                  'medium',row.get('medium_evm_db'),'full',row.get('full',{}).get('evm_db'),
                  'cost',cost,'slots',count,'remaining',round(time_left()),flush=True)
    manifest['elapsed']=time.monotonic()-START
    (HERE/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('FINISHED',manifest['winner'],'remaining',time_left(),flush=True)

if __name__ == '__main__':
    print(json.dumps({'start': START, 'deadline': DEADLINE, 'remaining': time_left()}),flush=True)
    run()
