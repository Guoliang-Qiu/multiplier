"""Timed deterministic wide deletion/compensation search on fixed stimulus."""
import importlib.util, json, math, random, sys, time
from pathlib import Path
import numpy as np
ROOT=Path('/home/guoliang/multiplier'); EXP=ROOT/'experiments/3/candidate_g0003_0006'
sys.path.insert(0,str(ROOT.parent/'open_question_solver'))
from tools.circuit_kit.circuit.simulation import _simulate_packed_values
start=time.monotonic(); deadline=start+30*60; seed=30060017; rng=random.Random(seed)
parent_path=EXP/'parent.py'; source=parent_path.read_text(); stimulus=np.load(ROOT/'stimulus.npy',allow_pickle=False).astype(np.int64,copy=False)

def load(path,tag):
    spec=importlib.util.spec_from_file_location(tag,path); mod=importlib.util.module_from_spec(spec);sys.modules[tag]=mod;spec.loader.exec_module(mod);return mod

def emit(ds,comp):
    header='DELETIONS = '+repr(tuple(sorted(ds)))+'\nCOMPENSATION = '+repr(tuple(comp))+'\n'
    injection='''        # Original coordinates are frozen after the parent's local substitutions.
        original = [tuple(bucket) for bucket in columns]
        for col, pos in sorted(DELETIONS, reverse=True):
            del columns[col][pos]
        for col, expression in COMPENSATION:
            if expression[0] == 'ONE':
                node = one
            elif expression[0] == 'SLOT':
                node = original[expression[1]][expression[2]]
            else:
                x, y = expression[1:]
                node = self._gate(expression[0], original[x[0]][x[1]], original[y[0]][y[1]])
            columns[col].append(node)
        return columns'''
    a,b=source.rsplit('        return columns',1)
    return (a+injection+b).replace('from __future__ import annotations\n','from __future__ import annotations\n'+header,1)

def evaluate(c,samples):
    raw=np.asarray(c.simulate_many(samples.tolist()),dtype=np.float64)
    ref=(samples[:,0]*samples[:,1]+samples[:,2]*samples[:,3]).astype(np.float64)/128
    err=ref-np.floor(raw/128+.5)
    return float(20*np.log10(np.linalg.norm(err)/np.linalg.norm(ref))),float(np.mean(err*err))

def values(c,samples,nodes):
    result={n:np.empty(len(samples),dtype=np.int8) for n in nodes}
    for off in range(0,len(samples),64):
        chunk=samples[off:off+64]; v=_simulate_packed_values(c,chunk.tolist(),input_width=9)
        for n,arr in result.items():arr[off:off+len(chunk)]=[(v[n]>>i)&1 for i in range(len(chunk))]
    return result

def main():
    broad=stimulus[::1024][:1027]; validation=stimulus[::128][:8209]
    mod=load(parent_path,'parent_wide')
    class Inspect(mod.Candidate):
        def _compress_columns(self):
            self.original=[tuple(b) for b in self._columns];return super()._compress_columns()
    parent=Inspect()._build_circuit(); cols=parent.original
    slots=[(c,p) for c in range(4,11) for p in range(len(cols[c]))]
    bits=values(parent,broad,{cols[c][p] for c,p in slots})
    weighted={s:(1<<s[0])*bits[cols[s[0]][s[1]]].astype(np.float64) for s in slots}
    p_raw=np.asarray(parent.simulate_many(broad.tolist()),dtype=np.int64)
    ref=(broad[:,0]*broad[:,1]+broad[:,2]*broad[:,3]).astype(np.float64)/128
    def proxy(ds,comp):
        residual=sum((weighted[s] for s in ds),np.zeros(len(broad)))
        for col,expr in comp:
            if expr[0]=='ONE':bit=1
            elif expr[0]=='SLOT':bit=bits[cols[expr[1]][expr[2]]]
            else:
                x,y=(bits[cols[z[0]][z[1]]] for z in expr[1:]);bit={'AND':lambda:x&y,'OR':lambda:x|y,'XOR':lambda:x^y}[expr[0]]()
            residual=residual-(1<<col)*np.asarray(bit,dtype=np.float64)
        err=ref-np.floor((p_raw-residual)/128+.5)
        mse=float(np.mean(err*err))
        return mse+.00010*(-len(ds)+2*len(comp)),mse
    observations=sorted(slots,key=lambda s:(s[0],s[1]))[:20]
    actions=[(c,('ONE',)) for c in (4,5,6,7,8,9)]
    actions += [(c,('SLOT',*s)) for c in (4,5,6,7,8,9) for s in observations]
    actions += [(max(4,min(9,s[0],t[0])),(op,s,t)) for i,s in enumerate(observations[:8]) for t in observations[i+1:12] for op in ('AND','OR','XOR')]
    def compensate(ds):
        chosen=[]
        for _ in range(min(8,max(2,len(ds)//3))):
            if time.monotonic()>=deadline:break
            score=proxy(ds,chosen)[0]
            best=min(actions,key=lambda a:proxy(ds,chosen+[a])[0])
            if proxy(ds,chosen+[best])[0] >= score-.00001:break
            chosen.append(best)
        for _ in range(1):
            for i in range(len(chosen)):
                if time.monotonic()>=deadline:break
                chosen[i]=min(actions,key=lambda a:proxy(ds,chosen[:i]+[a]+chosen[i+1:])[0])
        return chosen
    archive=json.loads((ROOT/'generations/pareto_archive/archive.json').read_text())
    manifest={'seed':seed,'start_monotonic':start,'deadline_monotonic':deadline,'stimulus':str(ROOT/'stimulus.npy'),
              'parent':{'gate_cost':parent.gatecost().total,'evm_db':-57.61668813404249,'partial_product_count':parent.partial_product_count},
              'archive_objectives':[r['objectives'] for r in archive['records']],
              'original_columns':{str(c):list(cols[c]) for c in range(4,11)},'trials':[],'shortlist':[]}
    def save(): (EXP/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    save()
    from collections import Counter
    counts=Counter(cols[c][p] for c,p in slots)
    orders=[sorted(slots,key=lambda s:(s[0],s[1])), sorted(slots,key=lambda s:abs(weighted[s].mean())),
            sorted(slots,key=lambda s:(-counts[cols[s[0]][s[1]]],s)), sorted(slots,key=lambda s:(s[1]%2,s[0],s[1]))]
    for _ in range(5):
        o=slots[:];rng.shuffle(o);orders.append(o)
    pool={}
    for order in orders:
        for n in (2,4,6,8,12,16,20,24):
            ds=frozenset(order[:n]);pool[ds]=proxy(ds,[])[0]
    beam=[frozenset()]
    for depth in range(1,25):
        if time.monotonic()>=deadline:break
        nexts={ds|{s} for ds in beam for s in slots if s not in ds}
        beam=sorted(nexts,key=lambda ds:proxy(ds,[])[0])[:5]
        if depth in (3,5,7,9,12,16,20,24):pool.update({ds:proxy(ds,[])[0] for ds in beam})
    for ds in list(pool):
        if len(ds)>5:
            short=min((ds-{s} for s in ds),key=lambda d:proxy(d,[])[0]);pool[short]=proxy(short,[])[0]
    ordered=[]
    for size in (2,4,6,8,12,16,20,24):
        ordered += sorted((ds for ds in pool if len(ds)==size),key=lambda d:pool[d])[:5]
    ordered += sorted(pool,key=lambda d:pool[d])[:25]
    seen=set(); survivors=[]; trials_dir=EXP/'trials';trials_dir.mkdir(exist_ok=True)
    for ds in ordered:
        if time.monotonic()>=deadline or len(manifest['trials'])>=80:break
        if ds in seen:continue
        seen.add(ds);comp=compensate(ds)
        if time.monotonic()>=deadline:break
        index=len(manifest['trials']);directory=trials_dir/('trial_%03d'%index);directory.mkdir(exist_ok=True)
        path=directory/'candidate.py';path.write_text(emit(ds,comp))
        row={'source':str(path),'deletions':sorted(ds),'compensation':comp,'proxy':proxy(ds,comp)[0]}
        try:
            c=load(path,'trial_wide_%03d'%index).build_circuit();c.validate()
            row['gate_cost']=c.gatecost().total;row['partial_product_count']=c.partial_product_count
            row['broad_evm_db'],row['broad_mse']=evaluate(c,broad)
            if row['broad_evm_db'] < -57.2 and row['gate_cost'] <= parent.gatecost().total+25:survivors.append(row)
        except Exception as e:row['exception']=repr(e)
        manifest['trials'].append(row);save()
    survivors.sort(key=lambda r:(r['gate_cost']+3*r['partial_product_count']+100*max(0,r['broad_evm_db']+57.6)))
    for row in survivors[:20]:
        if time.monotonic()>=deadline:break
        c=load(Path(row['source']),'validation_%d'%len(manifest['shortlist'])).build_circuit()
        row['validation_evm_db'],row['validation_mse']=evaluate(c,validation)
        manifest['shortlist'].append(row);save()
    manifest['shortlist'].sort(key=lambda r:(r['gate_cost']+3*r['partial_product_count']+150*max(0,r['validation_evm_db']+57.6)))
    manifest['elapsed_seconds']=time.monotonic()-start;manifest['status']='search_finished';save()
    print(json.dumps({'trials':len(manifest['trials']),'shortlist':len(manifest['shortlist']),'elapsed':manifest['elapsed_seconds'],'top':manifest['shortlist'][:4]}),flush=True)
if __name__=='__main__':main()
