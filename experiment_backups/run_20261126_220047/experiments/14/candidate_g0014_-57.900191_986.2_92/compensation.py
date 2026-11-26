"""Compact observation compensation across wide pre-compression deletion sets."""
import json,sys,time
from pathlib import Path
import numpy as np
from search import ROOT,within_budget,deadline
sys.path.insert(0,'/home/guoliang/open_question_solver')
text=(ROOT/'measured.py').read_text()
namespace={'__file__':str(ROOT/'measured.py'),'__name__':'compensation_driver'}
exec(compile(text[:text.index('# Probe each individual original slot')],str(ROOT/'measured.py'),'exec'),namespace)
orig=namespace['orig'];cols=namespace['cols'];slots=namespace['slots'];create=namespace['create'];load=namespace['load'];metrics=namespace['metrics']
samples=namespace['samples'];small=namespace['small'];large=namespace['large']
old=json.loads((ROOT/'measured_manifest.json').read_text())
prior=json.loads((ROOT/'manifest.json').read_text())
N=prior['trial_count']+len(old['trials']);rng=np.random.default_rng(140004)
manifest={'seed':140004,'start':json.loads((ROOT/'search_clock.json').read_text())['start'],'deadline':deadline,
          'parent':old['parent'],'earlier_trial_count':N,'trials':[]}
# Build a deterministic vectorized semantic observation table on the fixed external stimulus.
values=[None]*len(orig.nodes)
for ix,node in enumerate(orig.nodes):
    typ=node.kind
    if typ in ('ZERO','ONE'):values[ix]=np.full(len(small),int(typ=='ONE'),dtype=np.int8)
    elif typ.startswith('IN_'):
        bus='ABCD'.index(typ[-1]);bit=orig.input_ids.index(ix)%9
        values[ix]=((small[:,bus]>>bit)&1).astype(np.int8)
    else:
        v=[values[j] for j in node.inputs]
        if typ=='NOT':values[ix]=1-v[0]
        elif typ=='AND':values[ix]=v[0]&v[1]
        elif typ=='OR':values[ix]=v[0]|v[1]
        elif typ=='XOR':values[ix]=v[0]^v[1]
        elif typ=='MUX_XOR':values[ix]=v[4]^((v[0]&v[1])|(v[2]&v[3]))
        else:raise ValueError(typ)
features={p:values[cols[p[0]][p[1]]].astype(np.int32) for p in slots}
base=load(ROOT/'parent.py').build_circuit()
base_raw=np.asarray(base.simulate_many(small.tolist()),dtype=np.int64)
ref=(small[:,0]*small[:,1]+small[:,2]*small[:,3]).astype(np.float64)/128

def proxy(ds,actions):
    change=sum((features[p]*(1<<p[0]) for p in ds),np.zeros(len(small),dtype=np.int32))
    for p,col in actions:change -= (1<<col)*(features[p] if p is not None else 1)
    raw=base_raw-change
    e=ref-np.floor(raw/128+.5)
    return float(20*np.log10(np.linalg.norm(e)/np.linalg.norm(ref)))

def optimize(ds):
    remaining=[p for p in slots if p not in ds and p[0]<=8]
    opts=[(p,dest) for p in remaining for dest in range(4,9) if abs(p[0]-dest)<=1]
    opts += [(None,col) for col in range(4,9)]
    actions=[];score=proxy(ds,actions)
    for _ in range(min(8,len(ds))):
        if not within_budget(100):break
        best=(score,None)
        for action in opts:
            if action in actions:continue
            candidate=proxy(ds,actions+[action])
            if candidate<best[0]-0.0001:best=(candidate,action)
        if best[1] is None:break
        score=best[0];actions.append(best[1])
    return actions,score

# Mixed contiguous/sparse/restarter groups; order by rounded-error proxy and comp cost.
groups=[]
for width in range(2,13):
    for col in (4,5,6):
        rows=[p for p in slots if p[0] in range(col,min(col+3,11))]
        groups += [tuple(rows[i:i+width]) for i in range(min(5,len(rows)-width+1))]
    for _ in range(6):
        low=[p for p in slots if p[0]<=7]
        groups.append(tuple(low[int(i)] for i in rng.choice(len(low),size=min(width,len(low)),replace=False)))
groups += [tuple(p for p in slots if p[0] in (4,6,8)),tuple(p for p in slots if p[0] in (5,7))]
scored=[];seen=set()
for ds in groups:
    ds=tuple(sorted(set(ds)))
    if ds in seen or len(ds)>24:continue
    seen.add(ds)
    if not within_budget(100):break
    actions,score=optimize(ds)
    scored.append((score+0.003*len(actions)-.002*len(ds),ds,actions,score))
scored.sort(key=lambda x:x[0]);print('ranked',len(scored),'best',[(round(x[0],3),len(x[1]),len(x[2])) for x in scored[:12]],flush=True)
# Diversity by deletion size and objective, reserving trial budget for stages 2..12.
chosen=[];sizes=set()
for row in scored:
    size=len(row[1])
    if size not in sizes and row[3]<-56.4:
        chosen.append(row);sizes.add(size)
for row in scored:
    if len(chosen)>=15:break
    if row not in chosen and row[3]<-56.7:chosen.append(row)
for _,ds,actions,score in chosen[:max(0,80-N)]:
    if not within_budget(90):break
    folder=ROOT/'compensated'/f'{N:03d}';folder.mkdir(parents=True,exist_ok=True)
    path=folder/'candidate.py';path.write_text(create(ds,actions))
    item={'deletions':ds,'compensation':[{'observation':p,'column':col} for p,col in actions],
          'path':str(path),'proxy_evm_db':score,'seed':140004}
    try:
        circuit=load(path).build_circuit();circuit.validate()
        item['gate_cost']=circuit.gatecost().total;item['partial_product_count']=circuit.partial_product_count
        item['screen_evm_db']=metrics(circuit,small)
        if item['screen_evm_db']<-57.0 and within_budget(65):item['validation_evm_db']=metrics(circuit,large)
    except Exception as exc:item['error']=repr(exc)
    manifest['trials'].append(item);N+=1
    (ROOT/'compensated_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(N,len(ds),len(actions),round(score,3),item.get('gate_cost'),item.get('screen_evm_db'),item.get('validation_evm_db'),flush=True)
manifest['end']=time.monotonic();manifest['total_trials']=N
(ROOT/'compensated_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
