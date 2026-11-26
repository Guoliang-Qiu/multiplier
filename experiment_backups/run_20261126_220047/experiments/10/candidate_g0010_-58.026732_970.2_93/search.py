"""Deterministic 30-minute, fixed-stimulus wide partial-product search.

Only trial subclasses here import the parent; delivered finalists are standalone source.
The algebraic proxy ranks trials, never substitutes for full circuit evaluation.
"""
import importlib.util
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STATE = HERE / 'search_state.json'
SEED = 10006
if not STATE.exists():
    start = time.monotonic()
    STATE.write_text(json.dumps({'start': start, 'deadline': start + 30 * 60, 'seed': SEED, 'trial_count': 0}, indent=2) + '\n')
state = json.loads(STATE.read_text())
print('persistent deadline:', state, flush=True)
if __name__ == '__main__':
    sys.path.insert(0, str(ROOT.parent / 'open_question_solver'))
    spec = importlib.util.spec_from_file_location('frozen_parent', HERE / 'parent.py')
    parent = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parent)
    sys.path.insert(0, str(ROOT))
    import eval as evaluator

    samples = np.load(ROOT / 'stimulus.npy', mmap_mode='r')
    # Deterministic strided screens and validation both come exclusively from fixed stimulus.
    screen = np.asarray(samples[::128], dtype=np.int64)
    validation = np.asarray(samples[::32], dtype=np.int64)
    class Probe(parent.Candidate):
        def _compress_columns(self):
            self.original_columns = [col.copy() for col in self._columns]
            super()._compress_columns()
    baseline = Probe()._build_circuit()
    cols = baseline.original_columns
    slots = [(col, pos, node) for col in range(4, 11) for pos, node in enumerate(cols[col])]
    print('column slots:', [(k, len(c), c) for k,c in enumerate(cols[:11])], flush=True)
    inputs = screen
    # Vectorized pre-compression semantic node values; never infer don't-cares.
    values = [None] * len(baseline.nodes)
    for i, node in enumerate(baseline.nodes):
        kind = node.kind
        if kind == 'ZERO': v = np.zeros(len(inputs), dtype=np.uint8)
        elif kind == 'ONE': v = np.ones(len(inputs), dtype=np.uint8)
        elif kind.startswith('IN_'):
            bus = 'ABCD'.index(kind[-1]); bit = baseline.input_ids.index(i) % 9
            v = ((inputs[:,bus] >> bit) & 1).astype(np.uint8)
        elif kind == 'NOT': v = 1 - values[node.inputs[0]]
        elif kind == 'AND': v = values[node.inputs[0]] & values[node.inputs[1]]
        elif kind == 'OR': v = values[node.inputs[0]] | values[node.inputs[1]]
        elif kind == 'XOR': v = values[node.inputs[0]] ^ values[node.inputs[1]]
        elif kind == 'MUX_XOR':
            a,b,c,d,e = (values[j] for j in node.inputs)
            v = e ^ ((a & b) | (c & d))
        else: raise ValueError(kind)
        values[i] = v
    slotvalues = np.stack([values[n].astype(np.int32) * (1 << col) for col,pos,n in slots])
    original = np.array(baseline.simulate_many(screen.tolist()), dtype=np.int64)
    reference = (inputs[:,0]*inputs[:,1]+inputs[:,2]*inputs[:,3]).astype(np.float64) / 128
    denominator = np.linalg.norm(reference)
    parent_error = reference - np.floor(original / 128 + .5)
    rng = random.Random(SEED)
    archive = json.loads((ROOT / 'generations/pareto_archive/archive.json').read_text())['records']
    objectives = [r['objectives'] for r in archive]
    manifest = {'seed': SEED, 'start': state['start'], 'deadline': state['deadline'],
        'workload': str(ROOT/'stimulus.npy'), 'screen_stride': 128, 'validation_stride': 32,
        'parent': {'cost': 970.2, 'evm_db': -58.026732013627964, 'slots': 93},
        'columns_before_compression': [[int(x) for x in bucket] for bucket in cols], 'trials': []}
    manifest_path = HERE / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')

    def live(margin=0):
        return time.monotonic() + margin < state['deadline']

    def proxy(indices, actions=()):
        removed = slotvalues[list(indices)].sum(axis=0) if indices else 0
        added = sum(values[node].astype(np.int32) * (1 << col) for col,node in actions) if actions else 0
        approximate = original - removed + added
        err = reference - np.floor(approximate / 128 + .5)
        return 20 * np.log10(np.linalg.norm(err) / denominator), float(np.mean(err)), float(np.mean((err-parent_error)**2))

    # Outputs restricted to existing retained nodes, their complements and constants;
    # this admits shared observation reuse at zero additional logic cost.
    feature_nodes = sorted(set(n for col in cols[4:11] for n in col) |
        set(baseline.input_ids) | {baseline._one, baseline._zero})
    feature_nodes = [n for n in feature_nodes if any(n in bucket for bucket in cols[4:11]) or
        baseline.nodes[n].kind.startswith('IN_') or n in (baseline._zero, baseline._one)]
    # Candidate actions at arbitrary, potentially repeated columns, no numerical correction stage.
    actions = [(col,n) for col in range(4, 11) for n in feature_nodes]
    # Nearby compensation generally maximizes re-use and reduces boundary crossings.
    def compensate(indices):
        selected = []
        best = proxy(indices)[0]
        for depth in range(4):
            if not live(50): break
            winners = []
            removed_cols = {slots[i][0] for i in indices}
            for action in actions:
                if action[0] not in removed_cols and depth == 0: continue
                score, bias, deviation = proxy(indices, selected + [action])
                # Favor existing observations and fewer slots; score reflects rounded boundaries.
                rank = score + .012 * (depth+1) + .0005 * abs(action[0]-7)
                winners.append((rank, score, action))
            if not winners: break
            rank, score, action = min(winners)
            if score >= best - .008: break
            selected.append(action)
            best = score
        return selected, best

    # Greedy, backward elimination, beam variants, and random-restart hills.
    ranked = sorted(range(len(slots)), key=lambda i: (slots[i][0],
        float(slotvalues[i].mean()), rng.random()))
    pool = []
    for typ in range(6):
        if not live(75): break
        if typ == 0: order = ranked
        elif typ == 1: order = sorted(ranked, key=lambda i: (abs(float(slotvalues[i].mean())-15), slots[i][0]))
        elif typ == 2: order = sorted(ranked, key=lambda i: (-sum(slots[j][2] == slots[i][2] for j in ranked), slots[i][0]))
        elif typ == 3: order = sorted(ranked, key=lambda i: (slots[i][0], -float(slotvalues[i].mean())))
        else:
            order = ranked.copy(); rng.shuffle(order)
        chosen = []
        for size in range(1, 25):
            if not live(75): break
            available = [i for i in order if i not in chosen]
            if not available: break
            # Limited lookahead beam, with deterministic near-column candidates.
            choices = available[:min(len(available), 22)] if typ >= 4 else available
            scored = sorted((proxy(chosen+[i])[0] - .018*(len(chosen)+1), i) for i in choices)
            chosen.append(scored[0][1])
            if size in (1,2,3,4,6,8,10,12,16,20,24):
                pool.append((tuple(sorted(chosen)),typ))
            # Backward deletion against proxy (preserving deliberately broad sets).
            if size >= 6 and size % 4 == 0:
                worst = min(chosen, key=lambda i: proxy([j for j in chosen if j != i])[0])
                less = tuple(sorted(j for j in chosen if j != worst))
                pool.append((less,typ+6))
    unique = {}
    for indices,typ in pool:
        if indices not in unique: unique[indices] = typ
    # Include contiguous and sparse diverse groups explicitly.
    for col in range(4,9):
        candidates = [i for i in ranked if slots[i][0] in (col,col+1)]
        for size in (4,8,12,20,24):
            if len(candidates)>=size:
                ix=tuple(sorted(candidates[:size]));unique.setdefault(ix,12+col)
    ordered = sorted(unique.items(), key=lambda item: (proxy(item[0])[0]-.025*len(item[0]),-len(item[0])))
    print('proxy pools:',len(ordered), 'best:', [(len(ix),round(proxy(ix)[0],3)) for ix,_ in ordered[:10]],flush=True)

    source = (HERE/'parent.py').read_text()
    needle = '        return cols\n\n    def _compress_columns(self):'
    assert source.count(needle)==1
    # Readable standalone deletion and explicit, local compensation insertion.
    def generate(indices, action_nodes):
        slot_pairs = tuple(sorted((slots[i][0],slots[i][1]) for i in indices))
        additions = tuple((col,node) for col,node in action_nodes)
        inserted = '''        # Wide search: original (column, position) slots; reverse positions
        # per column so every index refers to the frozen original layout.
        deletions = %r
        for column, position in sorted(deletions, reverse=True):
            cols[column].pop(position)
        # Existing semantic observation nodes already computed for retained rows.
        # The node IDs refer to this exact construction and are checked below.
        observations = %r
        for column, node_id in observations:
            assert node_id < len(self.nodes)
            cols[column].append(node_id)
''' % (slot_pairs,additions)
        return source.replace(needle, inserted + needle), slot_pairs

    seen = set(); shortlist=[]
    for indices,typ in ordered:
        if not live(80) or len(manifest['trials'])>=80: break
        if indices in seen: continue
        seen.add(indices)
        initial = proxy(indices)[0]
        if initial > -54 and len(indices)<8: continue
        actions, predicted = compensate(indices)
        if predicted > -57.35: continue
        trialnum = len(manifest['trials'])
        folder=HERE / ('trial_%03d' % trialnum); folder.mkdir(exist_ok=True)
        text,pairs = generate(indices,actions)
        candidate_path=folder/'candidate.py';candidate_path.write_text(text)
        # Same trusted evaluator and same external stimulus (only deterministic slices).
        spec=importlib.util.spec_from_file_location('trial_%d'%trialnum,candidate_path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        circuit=module.build_circuit();circuit.validate()
        cost=circuit.gatecost().total
        rec={'deletions':pairs,'observations':[(col,int(n)) for col,n in actions],
            'heuristic':typ,'initial_proxy':initial,'compensated_proxy':predicted,
            'cost':cost,'partial_product_count':circuit.partial_product_count,
            'source':str(candidate_path)}
        raw=np.array(circuit.simulate_many(screen.tolist()),dtype=np.int64)
        rec['screen_evm_db']=float(evaluator._tap2_metrics(raw.tolist(),*screen.T)['evm_db'])
        if rec['screen_evm_db'] < -57.45 and live(50):
            raw=np.array(circuit.simulate_many(validation.tolist()),dtype=np.int64)
            rec['validation_evm_db']=float(evaluator._tap2_metrics(raw.tolist(),*validation.T)['evm_db'])
            if rec['validation_evm_db'] < -57.52 and live(65):
                # Full, authoritative eval.py, synchronous and bounded.
                run=subprocess.run([sys.executable,str(ROOT/'eval.py'),str(candidate_path),
                    '--stimulus-file',str(ROOT/'stimulus.npy')],capture_output=True,text=True,timeout=max(5,int(state['deadline']-time.monotonic()-20)))
                if run.returncode == 0:
                    rec['complete_metrics']=json.loads(run.stdout)
                    evm=rec['complete_metrics']['evm_db']
                    obj=[cost,evm,circuit.partial_product_count]
                    rec['objectives']=obj
                    rec['eligible']=evm < -57.6 and not any(all(x<=y for x,y in zip(other,obj)) for other in objectives)
                    if rec['eligible']:
                        shortlist.append(rec)
                        objectives.append(obj)
                else: rec['evaluation_error']=run.stderr
        manifest['trials'].append(rec)
        state['trial_count']=len(manifest['trials'])
        STATE.write_text(json.dumps(state,indent=2)+'\n')
        manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
        print('trial',trialnum,'removed',len(indices),'comp',len(actions),'cost',cost,
            'screen',round(rec['screen_evm_db'],3),'full',rec.get('objectives'),flush=True)
    manifest['search_finished_at']=time.monotonic()
    manifest['shortlist']=[r['source'] for r in shortlist]
    manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
    print('finished',len(manifest['trials']),'shortlist',len(shortlist),'remaining',state['deadline']-time.monotonic(),flush=True)
