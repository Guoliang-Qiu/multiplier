"""Focused singleton/backward-deletion continuation on the fixed workload."""
import importlib.util,json,time,random
from pathlib import Path
import numpy as np
P=Path('/home/guoliang/multiplier/experiments/3/candidate_g0003_0001');M=json.loads((P/'search_manifest.json').read_text());deadline=M['deadline_monotonic'];seed=M['seed'];rng=random.Random(seed+1)
parent=(P/'parent.py').read_text();mark='        return cols\n\n    def _compress_columns(self):';assert parent.count(mark)==1
samples=np.load('/home/guoliang/multiplier/stimulus.npy',mmap_mode='r');idx=np.arange(0,len(samples),128)[:8192];data=np.asarray(samples[idx],dtype=np.int64);reference=(data[:,0]*data[:,1]+data[:,2]*data[:,3])/128
previous={tuple(tuple(t) for t in x['deletions']) for x in M['trials']};slots=[(int(c),e['position']) for c,entries in M['original_columns'].items() for e in entries if int(c)<=10 and e['kind'] not in ('ONE','ZERO')]
def test(ds,comp):
    lines=['        # Reverse-position deletion of original weighted partial-product slots.']
    lines += [f'        cols[{c}].pop({p})' for c,p in sorted(ds,reverse=True)]
    lines += [f'        cols[{c}].append(one)' for c in comp]
    text=parent.replace(mark,'\n'.join(lines)+'\n'+mark)
    tid=len(M['trials']);directory=P/'trials'/f'{tid:03d}';directory.mkdir(exist_ok=True);path=directory/'candidate.py';path.write_text(text)
    spec=importlib.util.spec_from_file_location('focus_'+str(tid),path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);circuit=mod.build_circuit();circuit.validate()
    raw=np.asarray(circuit.simulate_many(data.tolist()),dtype=np.int64);err=reference-np.floor(raw/128+.5)
    record={'id':tid,'deletions':sorted(ds),'compensation':[(c,'ONE',None) for c in comp],'large_mse':float(np.mean(err*err)),'large_bias':float(np.mean(err)),'cost':circuit.gatecost().total,'partial_product_count':circuit.partial_product_count,'source':str(path),'iteration':'focused-singleton-and-neighborhood'}
    M['trials'].append(record);(P/'search_manifest.json').write_text(json.dumps(M,indent=2));return record
# Singletons across every eligible original position, including sparsely weighted columns.
ordered=sorted(slots,key=lambda t:(t[0],rng.random()))
for ds in [((c,p),) for c,p in ordered]:
    if len(M['trials'])>=80 or time.monotonic()>deadline-20:break
    if ds in previous:continue
    best=None
    for comp in ((),(4,),(5,),(6,),(7,),(8,)):
        if time.monotonic()>deadline-20:break
        # Workload subset screening; full verification only after finding a survivor.
        result=test(ds,comp)
        if best is None or result['large_mse']<best['large_mse']:best=result
        if len(M['trials'])>=80:break
    if best and best['large_mse']<.107:print('SURVIVOR',best,flush=True)
M['elapsed_search_seconds']=time.monotonic()-M['start_monotonic'];(P/'search_manifest.json').write_text(json.dumps(M,indent=2))
print('FINISHED',len(M['trials']),M['elapsed_search_seconds'])
