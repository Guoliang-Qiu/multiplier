"""Deterministic wide partial-product deletion search on the fixed workload."""
from __future__ import annotations
import time
START = 111132.681322475  # Captured at stage entry, never reset on recovery.
DEADLINE = START + 30 * 60
SEED = 110002
MAX_TRIALS = 80

import importlib.util
import json
import math
from pathlib import Path
import random
import sys
import numpy as np
ROOT = Path('/home/guoliang/multiplier')
HERE = ROOT / 'experiments/11/candidate_g0011_0002'
sys.path.insert(0, '/home/guoliang/open_question_solver')
from tools.circuit_kit.circuit.simulation import _simulate_packed_values


def load(path):
    spec = importlib.util.spec_from_file_location('frozen_wide_parent', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

PARENT = HERE / 'parent.py'
BASE = load(PARENT).Candidate
SAMPLES = np.load(ROOT / 'stimulus.npy', mmap_mode='r')
RNG = random.Random(SEED)
ARCHIVE = [rec['objectives'] for rec in json.loads((ROOT/'generations/pareto_archive/archive.json').read_text())['records']]
LOG = HERE/'manifest.json'

class Capture(BASE):
    def _product_columns(self, a,b,c,d,zero,one):
        cols = super()._product_columns(a,b,c,d,zero,one)
        self.original = [v.copy() for v in cols]
        return cols


def objective(raw, rows):
    ref = (rows[:,0].astype(np.int64)*rows[:,1] + rows[:,2].astype(np.int64)*rows[:,3]).astype(np.float64)/128
    err = ref - np.floor(np.asarray(raw, dtype=np.float64)/128+.5)
    return float(20*np.log10(np.linalg.norm(err)/np.linalg.norm(ref)))


def signal_values(circuit, nodes, rows):
    out = {n: np.zeros(len(rows),dtype=np.int8) for n in set(nodes)}
    for start in range(0,len(rows),64):
        block = rows[start:start+64]
        vals = _simulate_packed_values(circuit, [tuple(map(int,r)) for r in block], input_width=9)
        for n,v in out.items():
            bits = vals[n]
            v[start:start+len(block)] = [(bits>>j)&1 for j in range(len(block))]
    return out


def source(spec):
    text = PARENT.read_text()
    a = text.index('    def _product_columns(self, a, b, c, d, zero, one):')
    b = text.index('\ndef build_circuit():',a)
    lines = ['    def _product_columns(self, a, b, c, d, zero, one):',
             '        """Delete original weighted slots; insert local Boolean correction before compression."""',
             '        columns = self._product_columns_before_compensation(a, b, c, d, zero, one)',
             '        # Preserve the frozen parent statistical correction.',
             '        del columns[4][3]', '        columns[4].append(self._or(d[0], d[1]))',
             '        # All indices below refer to the original parent pre-compression layout.',
             '        for col, pos in '+repr(tuple(sorted(spec['delete'],reverse=True)))+':',
             '            del columns[col][pos]',
             '        # Observation signals are retained pre-compression column slots.',
             '        for col, kind, arg in '+repr(tuple(spec['comp']))+':',
             '            if kind == "one": node = one',
             '            elif kind == "slot": node = columns[arg[0]][arg[1]]',
             '            elif kind == "not_slot": node = self._not(columns[arg[0]][arg[1]])',
             '            elif kind == "and": node = self._and(columns[arg[0][0]][arg[0][1]], columns[arg[1][0]][arg[1][1]])',
             '            elif kind == "or": node = self._or(columns[arg[0][0]][arg[0][1]], columns[arg[1][0]][arg[1][1]])',
             '            else: raise ValueError(kind)',
             '            columns[col].append(node)',
             '        return columns', '']
    return text[:a]+'\n'.join(lines)+text[b:]


def build(spec):
    class Trial(BASE):
        def _product_columns(self,a,b,c,d,zero,one):
            cols=super()._product_columns(a,b,c,d,zero,one)
            for col,pos in sorted(spec['delete'],reverse=True):
                del cols[col][pos]
            for col,kind,arg in spec['comp']:
                if kind=='one': node=one
                elif kind in ('slot','not_slot'):
                    node=cols[arg[0]][arg[1]]
                    if kind=='not_slot': node=self._not(node)
                else:
                    x,y=arg
                    node=(self._and if kind=='and' else self._or)(cols[x[0]][x[1]],cols[y[0]][y[1]])
                cols[col].append(node)
            return cols
    return Trial()._build_circuit()


def nondominated(v, pool):
    return not any(all(x<=y+1e-9 for x,y in zip(p,v)) and any(x<y-1e-9 for x,y in zip(p,v)) for p in pool)


def main():
    if time.monotonic() >= DEADLINE:
        print('Deadline expired; leave parent unchanged');return
    parent=Capture()._build_circuit()
    cols=parent.original
    n=sum(map(len,cols))
    assert n==93
    slots=[(col,p) for col in range(4,11) for p,node in enumerate(cols[col]) if node not in (parent._zero,parent._one)]
    print('parent slots:', [(k,[(p,parent.nodes[node].kind,node) for p,node in enumerate(cols[k])]) for k in range(4,11)],flush=True)
    # Two deterministic nested subsets of precisely the supplied stimulus.
    short=SAMPLES[::128].copy()
    long=SAMPLES[::32].copy()
    parent_raw=np.array(parent.simulate_many(short.tolist()),dtype=np.int64)
    signal=signal_values(parent,[cols[c][p] for c,p in slots],short)
    vals={s:signal[cols[s[0]][s[1]]].astype(np.int64)*(1<<s[0]) for s in slots}
    ref=(short[:,0].astype(np.int64)*short[:,1]+short[:,2].astype(np.int64)*short[:,3]).astype(np.float64)/128
    parent_error=ref-np.floor(parent_raw/128+.5)
    # Reachability shares are coarse only: complete gatecost makes every acceptance decision.
    ranked=sorted(slots,key=lambda s:(np.mean(vals[s])/(1<<s[0]), s[0],s[1]))
    base={'delete':[], 'comp':[]}
    records=[]
    seen=set()
    best=None
    best_obj=[957.,-57.77611271366918,93]
    def proxy(D,comp):
        delta=sum((vals[x] for x in D),np.zeros(len(short),dtype=np.int64))
        for col,kind,arg in comp:
            if kind=='one': delta-=1<<col
            elif kind in ('slot','not_slot'):
                s=arg
                bit=signal[cols[s[0]][s[1]]].astype(np.int64)
                delta-=(bit if kind=='slot' else 1-bit)*(1<<col)
        err=ref-np.floor((parent_raw-delta)/128+.5)
        return float(np.mean(err*err))+ .000008*len(comp) - .000002*len(D)
    def compensate(D):
        # Coordinate descent in actual rounded-error proxy; constants and shared observation taps.
        cur=[]; baseline=proxy(D,cur)
        retained=[s for s in ranked if s not in D and s[0]<=9]
        options=[(col,'one',None) for col in range(4,11)]
        options += [(col,kind,s) for col in range(5,11) for s in retained for kind in ('slot','not_slot') if s[0]<=col]
        for it in range(8):
            if time.monotonic()>=DEADLINE:break
            candidates=sorted(((proxy(D,cur+[v]),v) for v in options),key=lambda x:x[0])
            if not candidates or candidates[0][0]>=baseline-1e-8:break
            baseline,v=candidates[0];cur.append(v)
        return cur,baseline
    def trial(D, label):
        nonlocal best,best_obj
        if time.monotonic() >= DEADLINE or len(records)>=MAX_TRIALS:return False
        D=tuple(sorted(set(D)))
        if not D or D in seen or len(D)>24:return False
        seen.add(D)
        comp,score=compensate(D)
        if time.monotonic()>=DEADLINE:return False
        spec={'delete':list(D),'comp':comp,'label':label,'proxy':score}
        try:
            c=build(spec)
            c.validate()
            cost=float(c.gatecost().total)
            evm=objective(c.simulate_many(short.tolist()),short)
            record={**spec,'gate_cost':cost,'pp_count':c.partial_product_count,'screen_evm':evm}
            if evm<-57.5 and cost<975 and time.monotonic()+5<DEADLINE:
                record['validation_evm']=objective(c.simulate_many(long.tolist()),long)
            records.append(record)
            if evm < -57.59 and cost < best_obj[0] and c.partial_product_count<=best_obj[2] and record.get('validation_evm',0)<-57.59:
                if time.monotonic()+42<DEADLINE:
                    full=objective(c.simulate_many(SAMPLES.tolist()),SAMPLES)
                    record['complete_evm']=full
                    obj=[cost,full,c.partial_product_count]
                    if full < -57.6 and nondominated(obj,ARCHIVE) and nondominated(obj,[best_obj]):
                        best=spec;best_obj=obj
                        (HERE/'best.py').write_text(source(spec))
                        print('NEW BEST',obj,'delete',D,'comp',comp,flush=True)
            print('trial',len(records),label,len(D),len(comp),cost,evm,record.get('validation_evm'),round(time.monotonic()-START,1),flush=True)
        except Exception as ex:
            records.append({**spec,'failure':repr(ex)})
            print('trial failure',repr(ex),flush=True)
        LOG.write_text(json.dumps({'start':START,'deadline':DEADLINE,'seed':SEED,'parent':[957.,-57.77611271366918,93], 'archive':ARCHIVE,'best_objectives':best_obj,'trials':records},indent=2))
        return True
    # Bias-ranked greedy, contiguous-column, sparse weighted, shared-node and diverse restart seeds.
    seeds=[]
    for k in (1,2,3,4,6,8,10,12,16,20,24):
        seeds += [(ranked[:k],'bias'),(sorted(slots,key=lambda s:(s[0],s[1]))[:k],'contiguous')]
        seeds.append((sorted(slots,key=lambda s:(-s[0],s[1]))[:k],'high-column'))
        seeds.append((RNG.sample(slots,min(k,len(slots))),'restart'))
    bynode={}
    for s in slots:bynode.setdefault(cols[s[0]][s[1]],[]).append(s)
    for repeated in bynode.values():
        if len(repeated)>1: seeds.append((repeated,'same-node'))
    for D,label in seeds:
        if time.monotonic()>=DEADLINE:break
        trial(D,label)
    # Seeded beam expansion and backward deletion on a cheap analytic rounded proxy.
    beam=[tuple()]
    for width in range(1,25):
        if time.monotonic()>=DEADLINE or len(records)>=MAX_TRIALS:break
        candidates=set()
        for D in beam:
            for s in slots:
                if s not in D:candidates.add(tuple(sorted(D+(s,))))
        scored=sorted(candidates,key=lambda D:proxy(D,[]))[:7]
        beam=scored
        for D in scored[:2]:trial(D,'beam')
        if width>=5 and width%4==0:
            for D in scored[:2]:
                for s in D:
                    if time.monotonic()>=DEADLINE:break
                    trial(tuple(x for x in D if x!=s),'backward')
    print('completed trials',len(records),'best',best_obj,'remaining',DEADLINE-time.monotonic(),flush=True)

if __name__=='__main__':main()
