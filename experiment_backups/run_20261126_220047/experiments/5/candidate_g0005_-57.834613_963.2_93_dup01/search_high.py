"""Second deterministic search: single high-column and sparse pair deletion with local correction."""
from pathlib import Path
import json
import time
# Execute shared read-only analysis definitions, stopping before first search driver loop.
exec(compile(Path(__file__).with_name('search.py').read_text().split('best = None\nseen = set(); count = 0')[0], __file__, 'exec'))
# Required independent stage timestamp and hard deadline from this driver's start.
start=time.monotonic()
deadline=start+30*60
manifest['start_monotonic']=start
manifest['search_phase']='high-column singleton, sparse pairs, selective compensation'
import itertools
items=sorted(slot_lookup,key=lambda k:(k[0],k[1]))
sets=[(k,) for k in items if k[0]>=5]
sets+=list(itertools.combinations([k for k in items if 5<=k[0]<=8],2))
sets=sorted(sets,key=lambda p:proxy(p))
# Pareto archive records are read-only objective triples.
archive=json.loads((ROOT/'generations/pareto_archive/archive.json').read_text())
frontier=[tuple(e['objectives']) for e in archive['records']]
best=None
for selected in sets:
    if time_left()<100 or len(manifest['trials'])>=80:break
    # Conditional compensation from retained semantic signals: constants and
    # local single-bit observations, including cross-column placement.
    actions=[()] + [((col,None),) for col in range(4,11)]
    for oc,op,n in observations:
        if (oc,op) not in selected and oc>=5 and oc<=9:
            for col in (oc,min(10,oc+1)):
                actions.append(((col,(oc,op)),))
    choices=sorted(actions,key=lambda action:proxy(selected,action))[:2]
    for compensation in choices:
        if time_left()<100 or len(manifest['trials'])>=80:break
        idx=len(manifest['trials']);folder=EXP/'trials2'/f'{idx:03d}';folder.mkdir(parents=True,exist_ok=True)
        src=folder/'candidate.py';src.write_text(source_for(selected,compensation))
        ent={'trial':idx,'deletions':list(selected),'compensation':list(compensation),
             'proxy':proxy(selected,compensation),'source':str(src.relative_to(ROOT))}
        try:
            circ=load(src).build_circuit();circ.validate()
            ent['gate_cost']=circ.gatecost().total;ent['partial_product_count']=circ.partial_product_count
            raw,_=evaluate_vector(circ,small);ent['screen_evm_db']=metrics(raw,reference_small)
            if ent['screen_evm_db']<-57.40 and (ent['gate_cost']<963.2 or ent['partial_product_count']<93):
                raw,_=evaluate_vector(circ,large);ent['validation_evm_db']=metrics(raw,reference_large)
                if ent['validation_evm_db']<-57.52 and time_left()>90:
                    import subprocess,os,sys
                    env=dict(os.environ,OPEN_QUESTION_SOLVER_ROOT=str(SOLVER))
                    gc=subprocess.run([sys.executable,str(ROOT/'gate_cost.py'),str(src)],capture_output=True,text=True,timeout=25,check=True,env=env)
                    ev=subprocess.run([sys.executable,str(ROOT/'eval.py'),str(src),'--stimulus-file',str(ROOT/'stimulus.npy')],capture_output=True,text=True,timeout=min(65,time_left()-5),check=True,env=env)
                    ent['full_gate_cost']=json.loads(gc.stdout);ent['full_eval']=json.loads(ev.stdout)
                    manifest['finalists'].append(idx)
                    triple=(ent['full_gate_cost']['gate_cost'],ent['full_eval']['evm_db'],ent['partial_product_count'])
                    ent['archive_dominated']=any(all(x<=y for x,y in zip(old,triple)) for old in frontier)
                    if triple[1]<-57.6 and not ent['archive_dominated'] and (best is None or triple<best[0]):best=(triple,str(src))
        except Exception as exc:ent['exception']=repr(exc)
        manifest['trials'].append(ent);save_manifest()
        print(json.dumps(ent),flush=True)
manifest['elapsed_seconds']=time.monotonic()-start
manifest['trial_count']=len(manifest['trials']);manifest['best']=best;save_manifest()
print('BEST',best,flush=True)
