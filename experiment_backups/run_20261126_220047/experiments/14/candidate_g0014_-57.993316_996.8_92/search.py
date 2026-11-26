"""Deterministic wide partial-product mutation; original clock never reset."""
import importlib.util
import json
import os
import pathlib
import random
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
CLOCK = HERE / 'search_clock.json'
if CLOCK.exists():
    clock = json.loads(CLOCK.read_text())
else:
    start = time.monotonic()
    clock = {'start': start, 'deadline': start + 30 * 60, 'budget_seconds': 1800, 'seed': 140007}
    CLOCK.write_text(json.dumps(clock, indent=2) + '\n')

def remaining():
    return clock['deadline'] - time.monotonic()

def budget_ok(reserve=0):
    return remaining() > reserve

sys.path.insert(0, '/home/guoliang/open_question_solver')
from tools.circuit_kit.circuit.multiplier.tap2_9bit_multiplier import WIDTH
ROOT = HERE.parents[2]
STIMULUS = ROOT / 'stimulus.npy'
SOURCE = (HERE / 'parent.py').read_text()
HEADER = SOURCE[:SOURCE.index('    def _product_columns(self, a, b, c, d, zero, one):')]
ORIGINAL = SOURCE[SOURCE.index('    def _product_columns(self, a, b, c, d, zero, one):'):SOURCE.index('\ndef build_circuit():')]
TAIL = SOURCE[SOURCE.index('\ndef build_circuit():'):]


def load(path):
    spec = importlib.util.spec_from_file_location('candidate_wide', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def simulate(circuit, samples, observations=()):
    """Vectorized exact node evaluation on slices of the external workload."""
    n = len(samples)
    values = [None] * len(circuit.nodes)
    for bus in range(4):
        for bit in range(WIDTH):
            values[circuit.input_ids[bus * WIDTH + bit]] = ((samples[:, bus] >> bit) & 1).astype(np.uint8)
    zeros = np.zeros(n, dtype=np.uint8)
    ones = np.ones(n, dtype=np.uint8)
    for index, node in enumerate(circuit.nodes):
        kind = node.kind
        if kind == 'ZERO': values[index] = zeros
        elif kind == 'ONE': values[index] = ones
        elif kind.startswith('IN_'): continue
        else:
            x = [values[j] for j in node.inputs]
            if kind == 'AND': v = x[0] & x[1]
            elif kind == 'OR': v = x[0] | x[1]
            elif kind == 'XOR': v = x[0] ^ x[1]
            elif kind == 'NOT': v = x[0] ^ 1
            elif kind == 'MUX_XOR': v = x[4] ^ ((x[0] & x[1]) | (x[2] & x[3]))
            else: raise ValueError(kind)
            values[index] = v
    raw = np.zeros(n, dtype=np.int64)
    for bit, node in enumerate(circuit.output_ids): raw += values[node].astype(np.int64) << bit
    raw[raw >= (1 << 18)] -= 1 << 19
    return raw, [values[j] for j in observations]


def evaluate_raw(raw, samples):
    target = samples[:, 0].astype(np.int64) * samples[:, 1] + samples[:, 2].astype(np.int64) * samples[:, 3]
    err = target - ((raw + 64) // 128) * 128
    return float(np.mean(err.astype(np.float64) ** 2)), float(err.mean()), float(np.mean(np.abs(err)))


def source_for(deleted, compensation):
    """Delete reverse-indexed *parent* slots; append local Boolean corrections."""
    body = '''    def _product_columns(self, a, b, c, d, zero, one):
        """Delete original parent slots, then insert explicit weighted local corrections."""
        columns = self._product_columns_before_compensation(a, b, c, d, zero, one)
        # Preserve the parent construction verbatim before wide mutation.
        del columns[3][1]
        del columns[3][0]
        columns[4].append(self._mux_xor(d[1], d[0], d[1],
                                        self._not(c[2]), self._and(d[0], c[3])))
        del columns[4][6]
        columns[4].append(one)
        del columns[4][1]
        columns[4].append(zero)
        del columns[4][6]
        # All positions below refer to the parent columns immediately above.
        saved = {(col, pos): columns[col][pos] for col, pos in ''' + repr(tuple(sorted({(col, pos) for _, expression, col in compensation for pos in expression if isinstance(pos, int)}))) + '''} if False else None
'''
    # Save only the observation positions actually used by compensation.
    obs = sorted({pair for _, operands, _ in compensation for pair in operands if isinstance(pair, tuple)})
    body = body[:body.index('        saved = ')]
    if obs:
        body += '        observed = {\n'
        for col, pos in obs:
            body += f'            ({col}, {pos}): columns[{col}][{pos}],\n'
        body += '        }\n'
    for col in sorted({c for c, _ in deleted}):
        positions = sorted((p for c, p in deleted if c == col), reverse=True)
        for pos in positions: body += f'        del columns[{col}][{pos}]\n'
    def operand(pair):
        if pair == 'one': return 'one'
        if pair == 'zero': return 'zero'
        return f'observed[{pair!r}]'
    for op, operands, col in compensation:
        if op == 'copy': expr = operand(operands[0])
        elif op == 'not': expr = 'self._not(' + operand(operands[0]) + ')'
        else: expr = f'self._{op}({operand(operands[0])}, {operand(operands[1])})'
        body += f'        columns[{col}].append({expr})\n'
    return HEADER + body + '        return columns\n' + TAIL


def parent_columns():
    base = load(HERE / 'parent.py').Candidate()
    a,b,c,d,z,o = base.setup()
    columns = base._product_columns(a,b,c,d,z,o)
    return base, columns


def pareto():
    archive = json.loads((ROOT / 'generations/pareto_archive/archive.json').read_text())
    population = [tuple(item['objectives']) for item in archive['records']]
    for path in sorted((ROOT / 'generations').glob('[0-9]*/*.json')):
        if 'candidate_' not in path.name: continue
        try:
            item = json.loads(path.read_text())
            obj = item.get('objectives')
            if obj is not None and len(obj) == 3: population.append(tuple(obj))
        except (ValueError, TypeError): pass
    return population


def main():
    if not budget_ok(140):
        print('Deadline insufficient for search; parent remains eligible')
        return
    rng = random.Random(clock['seed'])
    samples = np.load(STIMULUS, mmap_mode='r')
    small = np.asarray(samples[::256], dtype=np.int64)
    large = np.asarray(samples[::32], dtype=np.int64)
    base, cols = parent_columns()
    eligible = [(col,pos) for col in range(3,11) for pos,node in enumerate(cols[col]) if node not in (base._zero,base._one)]
    obs_nodes = [cols[col][pos] for col,pos in eligible]
    baseline = load(HERE / 'parent.py').build_circuit()
    baseline_raw, observations = simulate(baseline, small, obs_nodes)
    exact = small[:,0]*small[:,1]+small[:,2]*small[:,3]
    original_mse,_,_ = evaluate_raw(baseline_raw,small)
    slot_values = {pair: observations[i].astype(np.int64) for i,pair in enumerate(eligible)}
    slot_means = {str(pair): float(slot_values[pair].mean()) for pair in eligible}
    (HERE/'columns.json').write_text(json.dumps({'parent_slots': [[{'position':p,'node':int(node),'kind':base.nodes[node].kind,'mean':slot_means.get(str((col,p)))} for p,node in enumerate(bucket)] for col,bucket in enumerate(cols)], 'baseline_subset_mse':original_mse,'eligible_positions':eligible},indent=2)+'\n')
    print('baseline slots',sum(map(len,cols)),'eligible',len(eligible),'subset mse',original_mse, 'remaining',remaining(),flush=True)
    # The rounded proxy also detects crossings of the col-6 rounding boundary.
    def proxy(deleted, comp=()):
        delta = np.zeros(len(small),dtype=np.int64)
        for pair in deleted: delta -= slot_values[pair] * (1 << pair[0])
        for op,operands,col in comp:
            x = slot_values[operands[0]] if isinstance(operands[0],tuple) else int(operands[0]=='one')
            if op=='copy': v=x
            elif op=='not': v=1-x
            else:
                y=slot_values[operands[1]] if isinstance(operands[1],tuple) else int(operands[1]=='one')
                v= x&y if op=='and' else (x|y if op=='or' else x^y)
            delta += v * (1<<col)
        adjusted=baseline_raw+delta
        error=exact-((adjusted+64)//128)*128
        return float(np.mean(error.astype(np.float64)**2)),float(np.mean(delta)),float(np.var(delta)),float(np.count_nonzero((adjusted+64)//128 != (baseline_raw+64)//128)/len(small))
    # Deterministic seeded greedy, backward elimination, beam, and hill restarts.
    ranked = sorted(eligible,key=lambda pair:(proxy((pair,))[0]-original_mse)/(1+0.04*pair[0]))
    pools = []
    for seed in [(), *[(pair,) for pair in ranked[:8]]]:
        curr=set(seed)
        for step in range(24):
            if not budget_ok(130): break
            opts=[p for p in eligible if p not in curr and p[0]<=min(10,5+step//3)]
            if not opts: break
            choices=sorted(opts,key=lambda p:proxy(tuple(curr|{p}))[0]-original_mse-100*len(curr|{p}))[:4]
            if not choices: break
            curr.add(choices[0]); pools.append(tuple(sorted(curr)))
    for size in (2,4,6,8,12,16,20,24):
        if not budget_ok(130): break
        # Contiguous, sparse, bias-ranked and deliberately diverse patterns.
        pools.extend([tuple(ranked[:size]), tuple(sorted(eligible[:size])), tuple(sorted(eligible[::max(1,len(eligible)//size)][:size]))])
        for rep in range(6):
            if not budget_ok(130): break
            group=set(rng.sample(eligible,min(size,len(eligible))))
            for _ in range(8):
                if not budget_ok(130): break
                drop=rng.choice(tuple(sorted(group)))
                add=rng.choice(eligible)
                new=(group-{drop})|{add}
                if proxy(tuple(new))[0]<proxy(tuple(group))[0]:group=new
            pools.append(tuple(sorted(group)))
    pools=list(dict.fromkeys(x for x in pools if x and len(x)<=24))
    pools.sort(key=lambda x:(len(x)//3, proxy(x)[0]-original_mse-40*len(x)+3*sum(p[0] for p in x)))
    population=pareto()
    manifest={'clock':clock,'baseline':{'gate_cost':996.8,'evm_db':-57.99331559074916,'partial_product_count':92,'subset_mse':original_mse},'archive_size':len(population),'trials':[],'best':None}
    trials=HERE/'trials'; trials.mkdir(exist_ok=True)
    best=None
    attempted=set()
    def check(deleted, comp):
        nonlocal best
        signature=(tuple(sorted(deleted)),tuple((op,tuple(operands),col) for op,operands,col in comp))
        if signature in attempted or len(attempted)>=80 or not budget_ok(110):return
        attempted.add(signature)
        tid=len(attempted)
        folder=trials/f't{tid:03d}';folder.mkdir(exist_ok=True)
        path=folder/'candidate.py'
        path.write_text(source_for(deleted,comp))
        try:
            circuit=load(path).build_circuit()
            circuit.validate()
            cost=circuit.gatecost().total
            count=circuit.partial_product_count
            raw,_=simulate(circuit,small)
            mse,bias,mae=evaluate_raw(raw,small)
            result={'id':tid,'deletions':list(deleted),'compensation':[list(x) for x in comp],'proxy':proxy(deleted,comp),'screen':{'mse':mse,'bias':bias,'mae':mae},'gate_cost':cost,'partial_product_count':count,'source':str(path)}
            # Only validate trials with a plausible complete Pareto advantage.
            if mse<original_mse*1.32 and cost<1004 and count<=92 and budget_ok(90):
                raw_big,_=simulate(circuit,large)
                big=evaluate_raw(raw_big,large)
                result['validation']={'mse':big[0],'bias':big[1],'mae':big[2]}
                if big[0]<original_mse*1.16 and (best is None or (count,cost,big[0])<(best['partial_product_count'],best['gate_cost'],best['validation']['mse'])):
                    best=result
                    manifest['best']=result
            (folder/'metrics.json').write_text(json.dumps(result,indent=2)+'\n')
            manifest['trials'].append(result)
            (HERE/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
            print('trial',tid,'deleted',len(deleted),'comp',len(comp),'slots',count,'cost',cost,'mse',round(mse,1),'best',best['id'] if best else '-', 'remaining',round(remaining()),flush=True)
        except Exception as exc:
            manifest['trials'].append({'id':tid,'error':repr(exc)})
            (HERE/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
            print('trial failure',tid,repr(exc),flush=True)
    # The fixed baseline is explicitly retained whenever wide proxy worsens.
    for deleted in pools:
        if not budget_ok(110) or len(attempted)>=80:break
        p=proxy(deleted)
        if p[0]>original_mse*8 and len(deleted)>5:continue
        check(deleted,())
        if not budget_ok(110) or len(attempted)>=80:break
        # Conditional-mean/nearest-action plus greedy single and two-input
        # predicates; observation cone cost and slot-count penalized.
        residual=np.zeros(len(small),dtype=np.int64)
        for pair in deleted:residual+=slot_values[pair]*(1<<pair[0])
        candidates=[]
        retained=[x for x in eligible if x not in deleted and x[0]<=8]
        neighbors=sorted(retained,key=lambda x:abs(x[0]-max(v[0] for v in deleted)))[:20]
        for pair in neighbors:
            for col in range(max(3,pair[0]-1),min(10,pair[0]+2)):
                for op in ('copy','not'):
                    cmp=((op,(pair,),col),)
                    score=proxy(deleted,cmp)[0]+30+8*abs(col-pair[0])
                    candidates.append((score,cmp))
        for pair in neighbors[:9]:
            for other in neighbors[:9]:
                if pair==other:continue
                for op in ('and','or','xor'):
                    col=min(10,max(pair[0],other[0]))
                    cmp=((op,(pair,other),col),)
                    candidates.append((proxy(deleted,cmp)[0]+65,cmp))
        for score,cmp in sorted(candidates,key=lambda x:x[0])[:2]:
            if not budget_ok(110) or len(attempted)>=80:break
            if score < p[0]+150:check(deleted,cmp)
    manifest['completed_trials']=len(attempted)
    manifest['remaining_on_exit']=remaining()
    (HERE/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('finished',len(attempted),'best',best['id'] if best else None,'remaining',remaining(),flush=True)

if __name__ == '__main__': main()
