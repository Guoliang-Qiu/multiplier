"""Deterministic wide deletion search; resume uses the original monotonic deadline."""
import importlib.util
import json
import pathlib
import random
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent
WORK = ROOT.parents[2]
CLOCK = ROOT / 'deadline.json'
PARENT = (ROOT / 'parent.py').read_text()
PREFIX = PARENT[:PARENT.index('    def _product_columns(self, a, b, c, d, zero, one):', PARENT.index('    def _product_columns_before_compensation_previous'))]
SUFFIX = '\ndef build_circuit():\n    return Candidate()._build_circuit()\n'
sys.path.insert(0, '/home/guoliang/open_question_solver')
sys.path.insert(0, str(WORK))
import eval as evaluator

SEED = 120001
RNG = random.Random(SEED)
SAMPLES = np.load('/home/guoliang/multiplier/stimulus.npy', mmap_mode='r')
ARCHIVE = [r['objectives'] for r in json.loads((WORK/'generations/pareto_archive/archive.json').read_text())['records']]

def clock():
    if CLOCK.exists():
        return json.loads(CLOCK.read_text())
    start = time.monotonic()
    data = {'start': start, 'deadline': start + 30 * 60, 'budget_seconds': 1800}
    CLOCK.write_text(json.dumps(data, indent=2) + '\n')
    return data

INFO = clock()

def time_left():
    return INFO['deadline'] - time.monotonic()

def load(path):
    spec = importlib.util.spec_from_file_location('trial_candidate', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def make_source(deletions, compensation):
    """All positions refer to original parent columns before any deletion."""
    s = '''    def _product_columns(self, a, b, c, d, zero, one):
        """Delete original slots, then add explicit weighted local corrections.
        The inherited custom compressor and output assembly remain unchanged.
        """
        columns = self._product_columns_before_compensation_previous(a, b, c, d, zero, one)
        original = [bucket[:] for bucket in columns]
'''
    grouped = {}
    for col, pos in deletions:
        grouped.setdefault(col, []).append(pos)
    for col, positions in sorted(grouped.items()):
        for pos in sorted(positions, reverse=True):
            s += f'        del columns[{col}][{pos}]\n'
    for col, expr in compensation:
        if expr[0] == 'slot':
            value = f'original[{expr[1]}][{expr[2]}]'
        elif expr[0] == 'not':
            value = f'self._not(original[{expr[1]}][{expr[2]}])'
        elif expr[0] in ('and', 'or', 'xor'):
            value = f'self._{expr[0]}(original[{expr[1]}][{expr[2]}], original[{expr[3]}][{expr[4]}])'
        elif expr[0] == 'input':
            value = f'{expr[1]}[{expr[2]}]'
        else:
            value = expr[0]
        s += f'        columns[{col}].append({value})\n'
    return PREFIX + s + '        return columns\n' + SUFFIX

def evaluate_subset(circuit, sample):
    rows = np.asarray(SAMPLES[sample], dtype=np.int64)
    raw = np.asarray(circuit.simulate_many(rows.tolist()), dtype=np.float64)
    exact = (rows[:, 0]*rows[:, 1] + rows[:, 2]*rows[:, 3]).astype(np.float64) / 128
    err = exact - np.floor(raw/128 + .5)
    return {'evm_db': float(20*np.log10(np.linalg.norm(err)/np.linalg.norm(exact))),
            'rmse': float(np.sqrt(np.mean(err*err))), 'bias': float(np.mean(exact-raw/128)),
            'boundary_crossings': int(np.count_nonzero(np.floor(raw/128+.5) != np.floor(exact+.5)))}

SMALL = slice(None, None, 256)
LARGE = slice(None, None, 32)

def inspect():
    x = load(ROOT/'parent.py').Candidate()
    a,b,c,d,z,o = x.setup()
    cols = x._product_columns(a,b,c,d,z,o)
    listing = [{'column': k, 'position': p, 'node': node, 'kind': x.nodes[node].kind}
               for k in range(4,11) for p,node in enumerate(cols[k])]
    (ROOT/'original_slots.json').write_text(json.dumps(listing, indent=2)+'\n')
    return listing

def rank_slots(listing):
    from tools.circuit_kit.circuit.simulation import _simulate_packed_values
    x = load(ROOT/'parent.py').Candidate()
    a,b,c,d,z,o = x.setup()
    cols = x._product_columns(a,b,c,d,z,o)
    rows = np.asarray(SAMPLES[SMALL],dtype=np.int64)
    ids = sorted({slot['node'] for slot in listing})
    bits = {n: np.empty(len(rows), dtype=np.int8) for n in ids}
    for offset in range(0,len(rows),64):
        if time_left() < 80: break
        packed = _simulate_packed_values(x, rows[offset:offset+64].tolist(), input_width=9)
        for n in ids:
            v = packed[n]
            bits[n][offset:offset+64] = [(v >> i)&1 for i in range(min(64,len(rows)-offset))]
    for slot in listing:
        col, node = slot['column'], slot['node']
        slot['mean_weighted'] = float(np.mean(bits[node])) * (2**col)
        slot['variance_weighted'] = float(np.var(bits[node])) * (2**(2*col))
        slot['score'] = (slot['variance_weighted']**.5 + abs(slot['mean_weighted']))/128 + (3 if slot['kind']=='MUX_XOR' else 1)
    (ROOT/'slot_ranking.json').write_text(json.dumps(listing,indent=2)+'\n')
    return listing

def configurations(listing):
    """Seeded greedy, sparse, contiguous, backward-pruned, beam and restart families."""
    pairs = [(v['column'],v['position']) for v in listing if v['node'] not in (0,1)]
    ranked = sorted((v for v in listing if v['node'] not in (0,1)), key=lambda v:(v['score'],v['column'],v['position']))
    configs = []
    def put(ds, cs=(), name='greedy'):
        ds = tuple(sorted(set(ds)))
        if ds and len(ds)<=24 and len(cs)<=8 and (ds,tuple(cs)) not in [(x[0],x[1]) for x in configs]:
            configs.append((ds,tuple(cs),name))
    for n in (1,2,3,4,6,8,10,12,16,20,24):
        put([(v['column'],v['position']) for v in ranked[:n]],name='greedy')
        put([(v['column'],v['position']) for v in ranked[:n] if v['column']<=8],name='backward-pruned')
    for col in (5,6,7,8,9,10):
        row = [v for v in ranked if v['column']==col]
        for n in (2,4,6,8):
            put([(v['column'],v['position']) for v in row[:n]],name='contiguous')
    for n in (3,5,8,12,16,20,24):
        for offset in (0,1):
            subset = [v for i,v in enumerate(ranked) if i%2==offset][:n]
            put([(v['column'],v['position']) for v in subset],name='sparse-beam')
    for n in (4,8,12,16,20,24):
        for restart in range(3):
            pool = ranked[:min(len(ranked),n*2+8)]
            put([(v['column'],v['position']) for v in RNG.sample(pool,min(n,len(pool)))],name='random-restart')
    # Lowest weighted boundary columns permit substantial deletions with small error.
    for n in (2,4,6,8,12,16,20,24):
        put(pairs[:n],name='low-column')
    return configs

def trial(ds, cs, name, index):
    if time_left() < 90:
        return None
    directory = ROOT/'trials'/f'{index:03d}'
    directory.mkdir(parents=True,exist_ok=True)
    path = directory/'candidate.py'
    path.write_text(make_source(ds,cs))
    circuit = load(path).build_circuit()
    circuit.validate()
    cost = circuit.gatecost().total
    small = evaluate_subset(circuit,SMALL)
    record = {'index':index,'family':name,'seed':SEED,'deletions':ds,'compensation':cs,
              'cost':cost,'partial_product_count':circuit.partial_product_count,'small':small,
              'proxy':len(ds)*2 + (970.2-cost)*.03 - max(0,small['evm_db']+57.6)*30-len(cs)*2}
    if small['evm_db'] < -57.44 and time_left()>90:
        record['large'] = evaluate_subset(circuit,LARGE)
    (directory/'metrics.json').write_text(json.dumps(record,indent=2)+'\n')
    return record

def dominates(o, population=ARCHIVE):
    return any(all(x<=y+1e-8 for x,y in zip(p,o)) for p in population)

def run():
    listing=rank_slots(inspect())
    candidates=configurations(listing)
    manifest={'clock':INFO,'seed':SEED,'parent':{'objectives':[970.2,-57.71198998619433,91]},
              'archive_objectives':ARCHIVE,'original_slots':len(listing),'trials':[]}
    # Wide sets are prioritized alongside small seeds, not deferred indefinitely.
    candidates.sort(key=lambda t: (len(t[0]) not in (8,12,16,20,24), -len(t[0]),t[2]))
    for index,(ds,cs,name) in enumerate(candidates[:80]):
        if time_left()<90:break
        try:
            rec=trial(ds,cs,name,index)
        except Exception as exc:
            rec={'index':index,'deletions':ds,'error':repr(exc)}
        manifest['trials'].append(rec)
        (ROOT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        print(index,name,len(ds),rec.get('cost'),rec.get('small',{}).get('evm_db'), 'remaining',round(time_left(),1),flush=True)
    return manifest

if __name__=='__main__':
    if sys.argv[1:] == ['run']:run()
    else:print(json.dumps({**INFO,'remaining':time_left()}))
