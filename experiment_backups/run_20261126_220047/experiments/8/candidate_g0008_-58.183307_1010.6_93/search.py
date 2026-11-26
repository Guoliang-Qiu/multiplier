"""Deterministic bounded wide-slot heuristic search on the fixed evaluator stimulus.

Only product-column deletion and explicit compensation are changed; inherited
compressor/output code is never modified. The subset is a screening tool, never
an assertion of equivalence or a substitute for complete evaluator metrics.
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

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parents[2]
SOLVER = Path('/home/guoliang/open_question_solver')
sys.path.insert(0, str(SOLVER))
CLOCK = ROOT / 'search_clock.json'
if not CLOCK.exists():
    start = time.monotonic()
    CLOCK.write_text(json.dumps({'start': start, 'deadline': start + 30 * 60, 'budget_seconds': 1800, 'seed': 871002}, indent=2) + '\n')
clock = json.loads(CLOCK.read_text())
start, deadline = clock['start'], clock['deadline']
SEED = clock['seed']
STIMULUS = WORKSPACE / 'stimulus.npy'
PARENT = ROOT / 'parent.py'
MANIFEST = ROOT / 'manifest.json'

def time_left():
    return deadline - time.monotonic()

def check_deadline(need=0):
    return time_left() > need

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

parent = load(PARENT, 'frozen_parent_871002')

class Inspect(parent.Candidate):
    def _product_columns_before_compensation(self, a,b,c,d,zero,one):
        cols = super()._product_columns_before_compensation(a,b,c,d,zero,one)
        self.original = [list(row) for row in cols]
        return cols

class Trial(Inspect):
    deletes = ()
    additions = ()
    def _product_columns(self,a,b,c,d,zero,one):
        cols = super()._product_columns(a,b,c,d,zero,one)
        # Locate each retained original occurrence, accounting for original
        # already-deleted positions and other coincident, hash-consed nodes.
        removed = {(3,0),(3,1),(4,6)}
        for col in range(len(cols)):
            current = [node for pos,node in enumerate(self.original[col]) if (col,pos) not in removed]
            for pos in sorted((p for c,p in self.deletes if c == col),reverse=True):
                if pos >= len(self.original[col]) or (col,pos) in removed:
                    raise ValueError(('invalid original slot',col,pos))
                index = sum((col,i) not in removed for i in range(pos))
                assert cols[col][index] == self.original[col][pos]
                del cols[col][index]
        for col, expr in self.additions:
            if expr == 'ONE':
                node = one
            elif expr == 'ZERO':
                node = zero
            elif expr.startswith('INPUT:'):
                bus,bit = expr.split(':')[1:]
                node = {'a':a,'b':b,'c':c,'d':d}[bus][int(bit)]
            elif expr.startswith('NOT:'):
                bus,bit = expr.split(':')[1:]
                node = self._not({'a':a,'b':b,'c':c,'d':d}[bus][int(bit)])
            elif expr.startswith('SLOT:'):
                x,y = map(int,expr.split(':')[1:])
                node = self.original[x][y]
            else:
                raise ValueError(expr)
            cols[col].append(node)
        return cols

def vector_values(circuit, samples):
    """Vectorized gate semantics on rows drawn solely from stimulus.npy."""
    n = len(samples)
    values = [None] * len(circuit.nodes)
    for bus in range(4):
        for bit in range(9):
            values[circuit.input_ids[bus*9+bit]] = ((samples[:,bus] >> bit) & 1).astype(np.bool_)
    for i,node in enumerate(circuit.nodes):
        if values[i] is not None:
            continue
        op = node.kind
        if op == 'ZERO': values[i] = np.zeros(n,dtype=np.bool_)
        elif op == 'ONE': values[i] = np.ones(n,dtype=np.bool_)
        elif op == 'NOT': values[i] = ~values[node.inputs[0]]
        elif op == 'AND': values[i] = values[node.inputs[0]] & values[node.inputs[1]]
        elif op == 'OR': values[i] = values[node.inputs[0]] | values[node.inputs[1]]
        elif op == 'XOR': values[i] = values[node.inputs[0]] ^ values[node.inputs[1]]
        elif op == 'MUX_XOR':
            a,b,c,d,e = (values[j] for j in node.inputs)
            values[i] = e ^ ((a & b) | (c & d))
        else: raise ValueError(op)
    raw = np.zeros(n,dtype=np.int64)
    for bit,node in enumerate(circuit.output_ids):
        raw += values[node].astype(np.int64) << bit
    raw -= (raw >= (1 << 18)) * (1 << 19)
    return raw,values

def metrics(raw,samples):
    reference = (samples[:,0]*samples[:,1]+samples[:,2]*samples[:,3]).astype(np.float64)/128
    error = reference - np.floor(raw.astype(np.float64)/128 + .5)
    evm = 20*np.log10(np.linalg.norm(error)/np.linalg.norm(reference))
    return {'evm_db':float(evm),'rmse':float(np.sqrt(np.mean(error*error))),
            'bias':float(np.mean(error))}

def source_for(deletes,additions):
    source = PARENT.read_text()
    old = '''        del columns[4][6]
        # The deleted slot is replaced by the explicit unit compensation bit.'''
    # Additional original positions in column 4 precede the parent's appended G.
    grouped = {}
    for col,pos in deletes:
        grouped.setdefault(col,[]).append(pos)
    lines = []
    for col,positions in sorted(grouped.items()):
        for pos in sorted(positions,reverse=True):
            offset = (2 if col==3 else (1 if col==4 and pos>6 else 0))
            index = pos-offset
            lines.append(f'        del columns[{col}][{index}]  # original ({col}, {pos})')
    # Keep original deletion first; subsequent original indices in column 4
    # now shift by 1 after deletion at original (4,6).
    lines = []
    for col,positions in sorted(grouped.items()):
        for pos in sorted(positions,reverse=True):
            offset = (2 if col==3 else (1 if col==4 and pos>6 else 0))
            lines.append(f'        del columns[{col}][{pos-offset-(1 if col==4 and pos>6 else 0)}]  # original ({col}, {pos})')
    # Simpler, robust original position lookup uses original node identity and
    # column occurrence rank; custom class override constructs the layout.
    insertion = '''\n    # Wide local mutation: positions refer to the original uncompressed layout.\n'''
    insertion += '    WIDE_DELETES = '+repr(tuple(deletes))+'\n'
    insertion += '    WIDE_ADDITIONS = '+repr(tuple(additions))+'\n'
    replacement = '''        del columns[4][6]
        # The deleted slot is replaced by the explicit unit compensation bit.'''
    # Exact final source authored below, with the original parent stage preserved
    # and a small local stage helper for original-index bookkeeping.
    cls = '''\n    def _product_columns_before_compensation(self, a, b, c, d, zero, one):
        columns = super()._product_columns_before_compensation(a, b, c, d, zero, one)
        self._original_wide_columns = [list(bucket) for bucket in columns]
        return columns
'''
    # super() here resolves to MultiplierCircuit (no helper), so instead wrap
    # the existing helper by renaming its original definition in source.
    source = source.replace('def _product_columns_before_compensation(self, a, b, c, d, zero, one):',
                            'def _original_product_columns(self, a, b, c, d, zero, one):',1)
    anchor = '    def _compress_columns(self):'
    wrapper = '''    def _product_columns_before_compensation(self, a, b, c, d, zero, one):
        columns = self._original_product_columns(a, b, c, d, zero, one)
        self._original_wide_columns = [list(bucket) for bucket in columns]
        return columns

'''
    source = source.replace(anchor,wrapper+anchor,1)
    source = source.replace('        return columns\n\ndef build_circuit():', '''        # Delete only retained original slots, in descending position order.
        original_removed = {(3, 0), (3, 1), (4, 6)}
        for col in sorted({col for col, pos in self.WIDE_DELETES}):
            for pos in sorted((pos for c, pos in self.WIDE_DELETES if c == col), reverse=True):
                index = sum((col, i) not in original_removed for i in range(pos))
                assert columns[col][index] == self._original_wide_columns[col][pos]
                del columns[col][index]
        for col, expr in self.WIDE_ADDITIONS:
            if expr == 'ONE': node = one
            elif expr == 'ZERO': node = zero
            elif expr.startswith('SLOT:'):
                x, y = map(int, expr.split(':')[1:])
                node = self._original_wide_columns[x][y]
            else:
                bus, bit = expr.split(':')[1:]
                node = {'a': a, 'b': b, 'c': c, 'd': d}[bus][int(bit)]
                if expr.startswith('NOT:'): node = self._not(node)
            columns[col].append(node)
        return columns

def build_circuit():''',1)
    source = source.replace('class Candidate(MultiplierCircuit):',
                            'class Candidate(MultiplierCircuit):\n    # Wide local deletion and explicit pre-compression compensation only.\n    WIDE_DELETES = '+repr(tuple(deletes))+'\n    WIDE_ADDITIONS = '+repr(tuple(additions)),1)
    return source

def main():
    rng = random.Random(SEED)
    manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {'seed':SEED,'clock':clock,'parent':{},'trials':[]}
    samples_all = np.load(STIMULUS,mmap_mode='r')
    # Deterministic strided subsets retain every region of the configured workload.
    small = np.asarray(samples_all[::128],dtype=np.int64)
    large = np.asarray(samples_all[::16],dtype=np.int64)
    baseline = Inspect()._build_circuit()
    raw0, v0 = vector_values(baseline,small)
    parent_metrics = metrics(raw0,small)
    manifest['parent'] = {'cost':baseline.gatecost().total,'slots':baseline.partial_product_count,
                          'screen':parent_metrics,'full_evm_db':-58.18330682718984}
    original = baseline.original
    slots = [(col,p) for col in range(11) for p in range(len(original[col]))
             if (col,p) not in {(3,0),(3,1),(4,6)}]
    # Evaluate signed weighted slot signals; rank reachable-cone savings using
    # fanout-weighted unique node paths, and quantization-boundary crossings.
    residue = raw0 % 128
    ranking=[]
    for col,pos in slots:
        value=v0[original[col][pos]].astype(np.int64)
        delta = -(value << col)
        margin = np.minimum(residue, 127-residue)
        boundary = np.mean(np.abs(delta) > margin)
        bias = np.mean(delta)/128
        variance = np.std(delta)/128
        node = original[col][pos]
        shared = sum(node in row for row in original)
        score = 3.5 / (1+shared) + .5*boundary - 4*abs(bias) - 2*variance
        ranking.append((score,col,pos,float(bias),float(variance),float(boundary),int(node)))
    ranking.sort(reverse=True)
    manifest['slot_ranking'] = ranking
    MANIFEST.write_text(json.dumps(manifest,indent=2)+'\n')
    archive = json.loads((WORKSPACE/'generations/pareto_archive/archive.json').read_text())
    population = [tuple(r['objectives']) for r in archive['records']]
    for gen in (WORKSPACE/'generations').iterdir():
        if gen.is_dir() and gen.name.isdigit():
            for record in gen.glob('candidate_*.json'):
                try:
                    data=json.loads(record.read_text())
                    objectives=data.get('objectives') or data.get('details',{}).get('objectives')
                    if objectives and len(objectives)==3: population.append(tuple(objectives))
                except (ValueError,TypeError): pass
    manifest['population_size'] = len(population)
    best = None
    evaluated = {tuple(tuple(x) for x in t['deletes']) for t in manifest['trials']}
    candidates=[]
    ranked=[(c,p) for _,c,p,*_ in ranking]
    # Seeded greedy expansion, contiguous, sparse weighted, repeated-node,
    # backward pruning, beam variants, and random-restart hill-climbing.
    for width in (1,2,3,4,5,6,8,10,12,16,20,24):
        for offset in range(5): candidates.append(tuple(sorted(ranked[offset:offset+width])))
        for low in range(3,9):
            seq = [s for s in ranked if low <= s[0] <= min(10,low+2)]
            candidates.append(tuple(sorted(seq[:width])))
        for restart in range(5):
            pool = ranked[:min(len(ranked),max(14,width*4))]
            subset=rng.sample(pool,min(width,len(pool)))
            candidates.append(tuple(sorted(subset)))
    parent_score = parent_metrics['evm_db']
    for idx,deletes in enumerate(candidates):
        if len(manifest['trials']) >= 80 or not check_deadline(60): break
        if not deletes or deletes in evaluated: continue
        evaluated.add(deletes)
        trial = type('LocalTrial',(Trial,),{'deletes':deletes,'additions':()})()._build_circuit()
        raw, values = vector_values(trial,small)
        s=metrics(raw,small)
        cost=trial.gatecost().total
        # Rounded-error and bias heuristic: test constants and retained semantic
        # observations in nonconsecutive columns; no sampled don't-care claim.
        additions=()
        proxy=s['evm_db'] + .003*(cost-1010.6) + .03*(len(deletes))
        if s['evm_db'] > -57.0:
            correction_choices=[]
            for col in (3,4,5,6,7,8,9,10,11):
                for expr in ('ONE', 'INPUT:a:0','INPUT:b:0','INPUT:c:0','INPUT:d:0',
                             'INPUT:a:1','INPUT:d:1'):
                    if expr == 'ONE': bit=np.ones(len(small),dtype=np.int64)
                    else:
                        _,bus,bitindex=expr.split(':')
                        bit=(small[:,{'a':0,'b':1,'c':2,'d':3}[bus]] >> int(bitindex))&1
                    predicted=metrics(raw+(bit<<col),small)
                    correction_choices.append((predicted['evm_db'],col,expr))
            score,col,expr=min(correction_choices)
            if score < s['evm_db']-.002:
                additions=((col,expr),)
                trial = type('LocalTrial',(Trial,),{'deletes':deletes,'additions':additions})()._build_circuit()
                raw,_ = vector_values(trial,small)
                s=metrics(raw,small)
                cost=trial.gatecost().total
        objective=(float(cost),float(s['evm_db']),int(trial.partial_product_count))
        dominated=any(all(x<=y for x,y in zip(p,objective)) for p in population)
        entry={'index':len(manifest['trials']),'deletes':deletes,'additions':additions,
               'proxy':proxy,'screen':s,'cost':cost,'slots':objective[2],
               'screen_dominated':dominated,'remaining_seconds':time_left()}
        # Wider sets receive a validation subset only when screening is viable.
        if s['evm_db'] < -57.65 and cost < 1020 and check_deadline(65):
            largeraw,_=vector_values(trial,large)
            entry['validation']=metrics(largeraw,large)
            if entry['validation']['evm_db'] < -57.62:
                trial_dir=ROOT / ('trial_%03d'%entry['index'])
                trial_dir.mkdir(exist_ok=True)
                source=trial_dir/'candidate.py'
                source.write_text(source_for(deletes,additions))
                # Verify generated standalone code matches screening exactly.
                generated=load(source,'generated_trial_%d'%entry['index']).build_circuit()
                comparison,_=vector_values(generated,small)
                if not np.array_equal(raw,comparison):
                    entry['source_mismatch']=True
                else:
                    entry['source']=str(source)
                    if check_deadline(42):
                        env={**os.environ,'OPEN_QUESTION_SOLVER_ROOT':str(SOLVER)}
                        for label,args in [('gate_cost',[sys.executable,str(WORKSPACE/'gate_cost.py'),str(source)]),
                                           ('eval',[sys.executable,str(WORKSPACE/'eval.py'),str(source),'--stimulus-file',str(STIMULUS)])]:
                            result=subprocess.run(args,capture_output=True,text=True,env=env,
                                                  timeout=max(1,min(70,time_left()-5)))
                            if result.returncode: entry[label+'_error']=result.stderr
                            else: entry[label]=json.loads(result.stdout)
                        if 'eval' in entry and 'gate_cost' in entry:
                            complete=(entry['gate_cost']['gate_cost'],entry['eval']['evm_db'],entry['gate_cost']['partial_product_count'])
                            entry['complete_objectives']=complete
                            entry['population_dominated']=any(all(x<=y for x,y in zip(p,complete)) for p in population)
                            if complete[1] < -57.6 and not entry['population_dominated']:
                                if best is None or (complete[0]+20*complete[1]+2*complete[2] < best[0]):
                                    best=(complete[0]+20*complete[1]+2*complete[2],str(source),complete)
        manifest['trials'].append(entry)
        if best: manifest['best']={'source':best[1],'objectives':best[2]}
        MANIFEST.write_text(json.dumps(manifest,indent=2)+'\n')
        if entry['index'] % 10 == 0: print('trial',entry['index'],'left',round(time_left()),'best',manifest.get('best'),flush=True)
    print(json.dumps({'trials':len(manifest['trials']),'remaining':time_left(),'best':manifest.get('best')}),flush=True)

if __name__ == '__main__':
    main()
