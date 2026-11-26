"""Deterministic, deadline-bound wide original-slot deletion search.

Only the fixed external stimulus is loaded; screening subsets are deterministic
strides of it. The unmodified parent's compressor/output remain inherited.
"""
from __future__ import annotations
import importlib.util
import json
import time
from pathlib import Path
import numpy as np
from tools.circuit_kit.circuit.multiplier.tap2_9bit_multiplier import Circuit
from tools.circuit_kit.circuit.simulation import _simulate_packed_values

ROOT = Path('/home/guoliang/multiplier')
WORK = ROOT / 'experiments/14/candidate_g0014_0008'
CLOCK = json.loads((WORK/'search_clock.json').read_text())
START, DEADLINE, SEED = CLOCK['start_monotonic'], CLOCK['deadline_monotonic'], CLOCK['seed']
PARENT = (WORK/'parent.py').read_text()
STIM = np.load(ROOT/'stimulus.npy', allow_pickle=False)
assert STIM.ndim == 2 and STIM.shape[1] == 4
rng = np.random.default_rng(SEED)
spec = importlib.util.spec_from_file_location('frozen_parent', WORK/'parent.py')
parent = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parent)
BASE_DELETE = ((4, 1),)
BASE_COMP = ((4, ('one',)),)
ARCHIVE = json.loads((ROOT/'generations/pareto_archive/archive.json').read_text())
POP = [tuple(r['objectives']) for r in ARCHIVE['records']]
# Include all complete current-generation metadata as well as archive records.
for p in (ROOT/'generations/14').glob('*.json'):
    try:
        obj = json.loads(p.read_text()).get('objectives')
        if obj and len(obj) == 3: POP.append(tuple(obj))
    except (ValueError, OSError): pass

def within(seconds=0):
    return time.monotonic() + seconds < DEADLINE

def create(deletions, comp):
    dels = tuple(sorted(set(deletions)))
    assert len(dels) <= 24 and all(0 <= col <= 10 for col, _ in dels)
    assert len(comp) <= 8
    class Trial(parent.Candidate):
        def _product_columns(self, a, b, c, d, zero, one):
            cols = self._product_columns_before_compensation(a, b, c, d, zero, one)
            nodes = {}
            for col, expression in comp:
                if expression[0] == 'one': node = one
                elif expression[0] == 'slot': node = cols[expression[1]][expression[2]]
                else:
                    x, y = (cols[i][j] for i,j in expression[1:])
                    node = self._and(x,y) if expression[0] == 'and' else self._or(x,y) if expression[0] == 'or' else self._xor(x,y)
                nodes.setdefault(col, []).append(node)
            for col, pos in sorted(dels, reverse=True):
                del cols[col][pos]
            for col, values in nodes.items(): cols[col].extend(values)
            return cols
    return Trial()._build_circuit()

def values(circuit, inputs, ids):
    """Use the actual packed component simulator, including MUX_XOR."""
    output = np.zeros((len(ids), len(inputs)), dtype=np.uint8)
    for start in range(0,len(inputs),64):
        pack = _simulate_packed_values(circuit, inputs[start:start+64], input_width=9)
        for ix, node in enumerate(ids):
            n = int(pack[node]); sz = min(64, len(inputs)-start)
            output[ix,start:start+sz] = np.fromiter(((n >> k) & 1 for k in range(sz)), dtype=np.uint8,count=sz)
    return output

def metrics(circ, samples):
    raws=np.asarray(circ.simulate_many(samples.tolist()), dtype=np.int64)
    reference=(samples[:,0]*samples[:,1]+samples[:,2]*samples[:,3]).astype(float)
    e=reference/128-np.floor(raws/128+0.5)
    norm=np.sqrt(np.sum((reference/128)**2))
    return {'evm_db': float(20*np.log10(np.linalg.norm(e)/norm)), 'rmse':float(np.sqrt(np.mean(e*e))), 'bias':float(e.mean()), 'raws':raws}

# Original coordinates are frozen before compression, not inferred from node IDs.
probe=parent.Candidate()
a,b,c,d,z,o=probe.setup()
COLS=probe._product_columns_before_compensation(a,b,c,d,z,o)
SLOTS=[(col,pos) for col in range(4,11) for pos in range(len(COLS[col])) if (col,pos) != (4,1)]
NODES=[COLS[i][j] for i,j in SLOTS]
SMALL=STIM[::max(1,len(STIM)//4096)][:4096].copy()
LARGE=STIM[::max(1,len(STIM)//24000)][:24000].copy()
FEATURES=values(probe, SMALL.tolist(), NODES).astype(float)
base_circ=create(BASE_DELETE, BASE_COMP)
base=metrics(base_circ,SMALL)
base_raw=base['raws'].astype(float)
ref=(SMALL[:,0]*SMALL[:,1]+SMALL[:,2]*SMALL[:,3]).astype(float)
reference_error=ref-base_raw
parent_cost=base_circ.gatecost().total
print('start',START,'deadline',DEADLINE,'now',time.monotonic(),'original',sum(map(len,COLS)),'parent',parent_cost,'pop',len(POP),flush=True)
( WORK/'original_columns.json').write_text(json.dumps({str(i):[{'position':j,'node':n,'kind':probe.nodes[n].kind} for j,n in enumerate(COLS[i])] for i in range(11)},indent=2))

# True proxy uses signed contribution, rounded decision boundaries and bias.
slot_info={}
for k,slot in enumerate(SLOTS):
    col=slot[0]; val=FEATURES[k]*(2**col)
    amended=np.floor((base_raw-val)/128+0.5)
    target=ref/128
    proxy_err=np.mean((target-amended)**2)
    slot_info[slot]={'mean':float(val.mean()),'variance':float(val.var()),'proxy_mse':float(proxy_err),'crossings':int(np.count_nonzero(amended != np.floor(base_raw/128+0.5))), 'cone_cost': 0 if probe.nodes[NODES[k]].kind in ('ONE','ZERO') else 1}

def suggest(deletions):
    """Deterministic greedy coordinate fit over shared pre-compression observations."""
    missing=[s for s in deletions if s in slot_info]
    removed=sum(FEATURES[SLOTS.index(s)]*(2**s[0]) for s in missing) if missing else np.zeros(len(SMALL))
    predicted=base_raw-removed
    chosen=list(BASE_COMP)
    # Candidate predicates are retained weighted semantic nodes, constants and
    # shared two-input AND/OR combinations. Both products are present in pool.
    ranked=sorted((s for s in SLOTS if s not in deletions and s[0] <= 8),key=lambda s:(-slot_info[s]['crossings'],s))[:18]
    masks=[(('slot',*s),FEATURES[SLOTS.index(s)]) for s in ranked]
    masks += [(('one',),np.ones(len(SMALL)))]
    for ix in range(min(8-len(chosen), max(0,len(deletions)-1)+2)):
        if not within(2): break
        current=np.mean((ref/128-np.floor(predicted/128+0.5))**2)
        best=None
        for col in range(4,11):
            for expr,mask in masks:
                if (col,expr) in chosen: continue
                correction=mask*(2**col)
                q=np.floor((predicted+correction)/128+0.5)
                score=np.mean((ref/128-q)**2)+1e-7*(len(chosen)+1)+ (2e-7 if expr[0]!='one' else 0)
                if best is None or score<best[0]:best=(score,col,expr,correction)
        if best is None or best[0] >= current-1e-7:break
        _,col,expr,correction=best
        chosen.append((col,expr)); predicted+=correction
    pred=np.floor(predicted/128+0.5)
    return tuple(chosen),float(np.mean((ref/128-pred)**2))

manifest={'seed':SEED,'start_monotonic':START,'deadline_monotonic':DEADLINE,'stimulus':str(ROOT/'stimulus.npy'),'parent':{'gate_cost':parent_cost,'evm_db':-57.65402447296011,'partial_product_count':base_circ.partial_product_count},'trials':[], 'population':POP}
best=None
seen=set()
# Progressive sizes, contiguous low groups, bias ranks, sparse and deliberately
# diverse random restarts. Each trial recomputes the actual complete circuit.
ranked=sorted(SLOTS,key=lambda s:(slot_info[s]['proxy_mse'], -slot_info[s]['cone_cost'],s))
groups=[]
for s in ranked[:25]:groups.append((s,))
for width in (2,3,4,6,8,12,16,20,24):
    for mode in range(5):
        if mode==0: group=ranked[:width]
        elif mode==1:group=sorted(SLOTS,key=lambda s:(s[0],s[1]))[:width]
        elif mode==2:group=sorted(SLOTS,key=lambda s:(s[0],s[1]))[mode:mode+width]
        elif mode==3:group=list(rng.choice(len(SLOTS),size=min(width,len(SLOTS)),replace=False));group=[SLOTS[i] for i in group]
        else:group=sorted(SLOTS,key=lambda s:(slot_info[s]['mean'],s))[:width]
        groups.append(tuple(group))
# Beam-like seeded greedy expansion and backward deletion reorder options.
for start in ranked[:5]:
    chain=[start]
    for size in range(2,19):
        if not within(15):break
        choices=[s for s in ranked[:35] if s not in chain]
        if not choices:break
        chain.append(min(choices,key=lambda s:(slot_info[s]['proxy_mse']+sum(slot_info[t]['proxy_mse'] for t in chain)/len(chain),s)))
        if size in (2,3,4,6,8,12,16):groups.append(tuple(chain))
for index, group in enumerate(groups):
    if len(manifest['trials'])>=80 or not within(65):break
    deletions=tuple(sorted(set(BASE_DELETE+tuple(group))))
    if len(deletions)>24 or deletions in seen:continue
    seen.add(deletions)
    comp,proxy=suggest(deletions)
    if not within(60):break
    record={'trial':len(manifest['trials']),'deletions':deletions,'compensation':comp,'proxy_mse':proxy,'size':len(deletions),'time':time.monotonic()}
    try:
        circ=create(deletions,comp)
        result=metrics(circ,SMALL)
        record.update({'screen_evm_db':result['evm_db'],'gate_cost':circ.gatecost().total,'partial_product_count':circ.partial_product_count})
        if result['evm_db'] < -57.35 and within(55):
            large=metrics(circ,LARGE)
            record['validation_evm_db']=large['evm_db']
            obj=(record['gate_cost'],large['evm_db'],record['partial_product_count'])
            dominated=any(all(x<=y+1e-10 for x,y in zip(p,obj)) for p in POP)
            record['archive_dominated_proxy']=dominated
            if large['evm_db'] < -57.60 and not dominated:
                if best is None or (obj[0]+obj[2]*0.8, obj[1]) < (best[0][0]+best[0][2]*0.8,best[0][1]):
                    best=(obj,record)
                    (WORK/'shortlist.json').write_text(json.dumps(record,indent=2))
        print(record['trial'],len(deletions),len(comp),round(result['evm_db'],5),record['gate_cost'],record.get('validation_evm_db'),flush=True)
    except Exception as exc:
        record['error']=repr(exc)
        print('failed trial',record,flush=True)
    manifest['trials'].append(record)
    (WORK/'manifest.json').write_text(json.dumps(manifest,indent=2))
manifest['search_finished_monotonic']=time.monotonic()
manifest['best_shortlist']=best[1] if best else None
(WORK/'manifest.json').write_text(json.dumps(manifest,indent=2))
print('search complete',len(manifest['trials']),'best',best[0] if best else None,'time',time.monotonic(),flush=True)
