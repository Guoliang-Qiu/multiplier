"""Deterministic budgeted wide slot deletion search using fixed stimulus."""
import importlib.util, json, os, random, subprocess, sys, time
from pathlib import Path
import numpy as np
ROOT=Path('/home/guoliang/multiplier'); HERE=ROOT/'experiments/5/candidate_g0005_0008'
PARENT=HERE/'parent.py'; MANIFEST=HERE/'manifest.json'; SEED=925008
rng=random.Random(SEED)
if MANIFEST.exists(): state=json.loads(MANIFEST.read_text())
else:
    start=time.monotonic(); deadline=start+30*60
    state={'start_monotonic':start,'deadline_monotonic':deadline,'seed':SEED,'budget_seconds':1800,'trials':[],'finalists':[],'chosen':None,'parent':{'gate_cost':963.2,'evm_db':-57.83461265306508,'partial_product_count':93}}
    MANIFEST.write_text(json.dumps(state,indent=2))
sys.path.insert(0,'/home/guoliang/open_question_solver')
samples=np.load(ROOT/'stimulus.npy',mmap_mode='r'); small=samples[::128]; large=samples[::16]
def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path); module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module;spec.loader.exec_module(module);return module
base=load(PARENT,'wide_parent').Candidate();a,b,c,d,z,o=base.setup();original=base._product_columns(a,b,c,d,z,o)
slots=[(col,pos) for col in range(4,11) for pos,node in enumerate(original[col]) if node not in (z,o)]
layout=HERE/'original_columns.json'
if not layout.exists():layout.write_text(json.dumps({str(i):[{'position':j,'node':n,'kind':base.nodes[n].kind} for j,n in enumerate(bucket)] for i,bucket in enumerate(original)},indent=2))
source=PARENT.read_text(); needle='        # Statistical substitution of column 4, slot 4.\n        cols[4][4] = zero\n        return cols';assert source.count(needle)==1

def make_source(rem,comp):
    assert len(rem)<=24 and len(comp)<=8 and all(s in slots for s in rem)
    observed=tuple(sorted({(src_col,src_pos) for _,src_col,src_pos,kind in comp if kind!='one'}))
    code='        # Original weighted-slot positions; remove in reverse order.\n'
    code+='        observations = {(col, pos): cols[col][pos] for col, pos in '+repr(observed)+'}\n'
    code+='        for col, pos in '+repr(tuple(sorted(rem,reverse=True)))+':\n            cols[col].pop(pos)\n'
    for col,src_col,src_pos,kind in comp:
        expr='one' if kind=='one' else (f'observations[{(src_col,src_pos)!r}]' if kind=='observation' else f'self._not(observations[{(src_col,src_pos)!r}])')
        code+=f'        cols[{col}].append({expr})\n'
    return source.replace(needle,needle.replace('        return cols',code+'        return cols'))
def screen(circuit,subset):
    raw=np.asarray(circuit.simulate_many(subset.tolist()),dtype=np.float64)
    true=(subset[:,0].astype(np.float64)*subset[:,1]+subset[:,2].astype(np.float64)*subset[:,3])/128
    error=true-np.floor(raw/128+0.5)
    return {'evm_db':float(20*np.log10(np.linalg.norm(error)/np.linalg.norm(true))),'mse':float(np.mean(error*error)),'bias':float(np.mean(error))}
def objective(t):return t['small']['evm_db']+.015*t['removed']-.018*t['comp_slots']+.001*(963.2-t['gate_cost'])-.05*abs(t['small']['bias'])
def proposals(index):
    low=[s for s in slots if s[0]<=7];size=[1,2,3,4,5,7,10,14,18,24][min(index//8,9)];mode=index%8
    if mode==0:return tuple(low[:size])
    if mode==1:return tuple(low[-size:])
    if mode==2:return tuple(slots[:size])
    if mode==3:return tuple(sorted(slots,key=lambda s:(s[0]%2,s[0],s[1]))[:size])
    if mode==4:return tuple(sorted(slots,key=lambda s:(abs(s[0]-7),s[1]))[:size])
    if mode==5:
        prev=[t for t in state['trials'] if t.get('large') and t['large']['evm_db']<-57.35]
        if prev:
            old=[tuple(p) for p in max(prev,key=objective)['deletions']];pool=[s for s in slots if s not in old];rng.shuffle(pool)
            return tuple((old+pool)[:size])
    if mode==6:
        prev=[t for t in state['trials'] if len(t['deletions'])>size]
        if prev:return tuple(tuple(p) for p in max(prev,key=objective)['deletions'][-size:])
    return tuple(rng.sample(slots,min(size,len(slots))))
def run_one(index):
    rem=proposals(index);options=[()]
    if rem:
        col,pos=rem[0]; options += [((min(col+1,10),-1,-1,'one'),),((min(col+2,10),-1,-1,'one'),)]
        kept=[s for s in slots if s not in rem and s[0]<=8]
        if kept:
            src=kept[index%len(kept)];options.append(((src[0],src[0],src[1],'observation'),))
    best=None
    for j,comp in enumerate(options):
        if time.monotonic()+12>=state['deadline_monotonic']:break
        path=HERE/'trials'/f'trial_{index:03d}_{j}.py';path.parent.mkdir(parents=True,exist_ok=True);path.write_text(make_source(rem,comp))
        try:
            circuit=load(path,f'wide_trial_{index}_{j}').build_circuit();circuit.validate()
            t={'source':str(path.relative_to(ROOT)),'deletions':rem,'compensation':comp,'removed':len(rem),'comp_slots':len(comp),'gate_cost':circuit.gatecost().total,'partial_product_count':circuit.partial_product_count,'small':screen(circuit,small)}
            t['proxy_score']=objective(t)
            if best is None or t['proxy_score']>best['proxy_score']:best=t
        except Exception as exc:state.setdefault('errors',[]).append({'index':index,'source':str(path),'error':repr(exc)})
    if best is not None:
        if time.monotonic()+15<state['deadline_monotonic'] and best['small']['evm_db']<-57.3:
            best['large']=screen(load(ROOT/best['source'],f'wide_large_{index}').build_circuit(),large)
        state['trials'].append(best)
        if best.get('large',{}).get('evm_db',0)<-57.68 and best['gate_cost']<963.2 and best['partial_product_count']<93 and time.monotonic()+115<state['deadline_monotonic']:
            path=ROOT/best['source'];env=os.environ.copy();env['OPEN_QUESTION_SOLVER_ROOT']='/home/guoliang/open_question_solver'
            cost=json.loads(subprocess.check_output([sys.executable,str(ROOT/'gate_cost.py'),str(path)],env=env,text=True,timeout=20))
            metrics=json.loads(subprocess.check_output([sys.executable,str(ROOT/'eval.py'),str(path),'--stimulus-file',str(ROOT/'stimulus.npy')],env=env,text=True,timeout=110))
            best['complete']={**cost,**metrics};state['finalists'].append(best['source'])
            if metrics['evm_db']<-57.6:
                champion=state.get('chosen')
                if champion is None or (cost['gate_cost']<champion['gate_cost'] and metrics['evm_db']<=champion['evm_db']) or (cost['partial_product_count']<champion['partial_product_count'] and metrics['evm_db']<=champion['evm_db']):
                    state['chosen']={'source':best['source'],'gate_cost':cost['gate_cost'],'evm_db':metrics['evm_db'],'partial_product_count':cost['partial_product_count']}
    MANIFEST.write_text(json.dumps(state,indent=2))
if __name__=='__main__':
    end=time.monotonic()+float(sys.argv[1] if len(sys.argv)>1 else '95')
    while len(state['trials'])<80 and time.monotonic()+15<min(state['deadline_monotonic'],end):run_one(len(state['trials']))
    print(json.dumps({'trials':len(state['trials']),'elapsed':time.monotonic()-state['start_monotonic'],'remaining':state['deadline_monotonic']-time.monotonic(),'chosen':state['chosen'],'errors':state.get('errors',[])[-2:]},indent=2))
