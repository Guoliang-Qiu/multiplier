"""Six remaining trials of the fixed 80-configuration cap; focused stumps."""
import json, os, sys, subprocess, time
from pathlib import Path
import numpy as np
root=Path('/home/guoliang/multiplier')
here=root/'experiments/1/candidate_g0001_0000'
text=(here/'search.py').read_text()
# Reuse search-driver proxy, parent baseline, fixed-stimulus DAG evaluator, and
# rendering without rerunning its broad-search trial loop.
namespace={'__file__':str(here/'search.py')}
exec(compile(text.split('# Seeded beam over broad proxy scores')[0],str(here/'search.py'),'exec'),namespace)
g=namespace
m=json.loads((here/'manifest.json').read_text())
assert len(m['trials'])==74
pools=[]
for ds in [((4,0),(4,4)),((4,1),),((5,6),),((4,1),(5,6)),((5,6),(6,7)),((4,4),)]:
    # Retained semantic stumps and OR/AND combinations of two observations;
    # score signed bias/rounding before committing any circuit trial.
    retained=[n for (k,j),n in g['slots'].items() if (k,j) not in ds and 4<=k<=7]
    options=[(k,n) for k in (4,5,6) for n in set(retained)|{1}]
    ranked=sorted(((g['proxy'](ds,[bit])[0],bit) for bit in options),key=lambda x:x[0])[:12]
    choices=[([],g['proxy'](ds,[])[0])]
    for score,bit in ranked: choices.append(([bit],score))
    for _,bit in ranked[:6]:
        for _,bit2 in ranked[:6]:
            bits=[bit,bit2]
            choices.append((bits,g['proxy'](ds,bits)[0]))
    for bits,score in sorted(choices,key=lambda x:x[1])[:3]:
        pools.append((score,tuple(ds),bits))
# Distinct deletion families, with at least one wide deletion and 1-3 slots.
pools.sort(key=lambda x:x[0])
chosen=[]
for entry in pools:
    if entry[1] not in [v[1] for v in chosen]:chosen.append(entry)
chosen=chosen[:6]
for i,(score,ds,bits) in enumerate(chosen):
    if time.monotonic()>=g['deadline']:break
    target=here/'trials'/f'focused_{i:02d}'
    target.mkdir(exist_ok=True)
    src=target/'candidate.py'
    src.write_text(g['render'](ds,bits))
    try:
        circuit=g['load'](src).build_circuit(); circuit.validate()
        raw,_=g['simulate'](circuit,g['idx1'])
        error=np.floor(raw/128+.5)-g['ref']/128
        mse=float(np.mean(error*error))
        entry={'deletions':list(map(list,ds)),'compensation':[{'column':k,'observation_node':n} for k,n in bits],'proxy_mse':score,'screen_mse':mse,'gate_cost':circuit.gatecost().total,'partial_product_count':circuit.partial_product_count,'path':str(src)}
        raw2,_=g['simulate'](circuit,g['idx2'])
        data=g['samples'][g['idx2']]
        ref2=(data[:,0]*data[:,1]+data[:,2]*data[:,3])/128
        entry['validation_mse']=float(np.mean((np.floor(raw2/128+.5)-ref2)**2))
        if entry['validation_mse']<.101 and (entry['gate_cost']<969.2 or entry['partial_product_count']<92) and g['deadline']-time.monotonic()>65:
            cmd=[sys.executable,str(root/'eval.py'),str(src),'--stimulus-file',str(g['STIM'])]
            result=subprocess.run(cmd,capture_output=True,text=True,timeout=min(75,g['deadline']-time.monotonic()-5),env=dict(os.environ,OPEN_QUESTION_SOLVER_ROOT='/home/guoliang/open_question_solver'))
            if result.returncode:entry['eval_error']=result.stderr
            else:
                performance=json.loads(result.stdout)
                entry['complete_metrics']=performance
                entry['objectives']=[entry['gate_cost'],performance['evm_db'],entry['partial_product_count']]
                entry['nondominated']=not any(g['dominates'](p,entry['objectives']) or p==entry['objectives'] for p in m['population'])
                if performance['evm_db']< -57.6 and entry['nondominated']:
                    m['finalists'].append(entry);m['chosen']=entry
        m['trials'].append(entry)
    except Exception as exc:m['trials'].append({'path':str(src),'error':repr(exc)})
    (here/'manifest.json').write_text(json.dumps(m,indent=2))
print('six focused trial results',[(x.get('gate_cost'),x.get('validation_mse'),x.get('objectives')) for x in m['trials'][-6:]],flush=True)
