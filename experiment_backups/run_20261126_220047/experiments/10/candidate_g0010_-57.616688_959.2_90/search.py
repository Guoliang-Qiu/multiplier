"""Deterministic wide mutation search on fixed external workload."""
import importlib.util, json, pathlib, random, subprocess, sys, time
import numpy as np
ROOT=pathlib.Path('/home/guoliang/multiplier'); HERE=ROOT/'experiments/10/candidate_g0010_0007'
sys.path[:0]=[str(ROOT),'/home/guoliang/open_question_solver']
from tools.circuit_kit.circuit.multiplier.tap2_9bit_multiplier import _simulate_packed_values
clock=json.loads((HERE/'search_clock.json').read_text()); start=clock['start']; deadline=clock['deadline']; seed=1007; rng=random.Random(seed)
source=(HERE/'parent.py').read_text(); anchor='        return columns\n\ndef build_circuit():';assert source.count(anchor)==1
stim=np.load(ROOT/'stimulus.npy',allow_pickle=False); small=stim[np.linspace(0,len(stim)-1,2048,dtype=int)];large=stim[np.linspace(0,len(stim)-1,16384,dtype=int)]
def load(path,name):
 spec=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
pm=load(HERE/'parent.py','frozen_wide_parent')
class Capture(pm.Candidate):
 def _compress_columns(self):
  self.original=[c[:] for c in self._columns];super()._compress_columns()
parent=Capture()._build_circuit();cols=parent.original;assert sum(map(len,cols))==90
slots=[(c,p,n) for c,arr in enumerate(cols[:11]) for p,n in enumerate(arr) if c>=4 and n not in (parent._zero,parent._one)]
def values(circ,data,ids):
 out=[[] for _ in ids]
 for j in range(0,len(data),64):
  chunk=data[j:j+64].tolist();v=_simulate_packed_values(circ,chunk,input_width=9)
  for k,n in enumerate(ids):out[k].extend((v[n]>>t)&1 for t in range(len(chunk)))
 return np.asarray(out,dtype=np.int32)
v=values(parent,small,[n for c,p,n in slots]);weight=np.asarray([1<<c for c,p,n in slots],dtype=np.int32); contributions=v*weight[:,None]
raw=np.asarray(parent.simulate_many(small.tolist()),dtype=np.int64); ref=(small[:,0]*small[:,1]+small[:,2]*small[:,3]).astype(float)/128
err=raw-(small[:,0]*small[:,1]+small[:,2]*small[:,3]); parent_screen=None
def evm(raw,ref):return float(20*np.log10(np.linalg.norm(ref-np.floor(np.asarray(raw)/128+.5))/np.linalg.norm(ref)))
parent_screen=evm(raw,ref);print('PARENT',parent.gatecost().total,parent_screen,'remaining',deadline-time.monotonic(),flush=True)
order=sorted(range(len(slots)),key=lambda i:(weight[i]*(v[i].mean()+.02),slots[i][0],slots[i][1]));plans=[]
def proxy(selected,comp):
 delta=-contributions[list(selected)].sum(axis=0) if selected else np.zeros(len(small),dtype=np.int32)
 for c,b,op,obs in comp:delta+=b*(1<<c)
 adjusted=raw+delta; crossing=np.mean(np.floor(adjusted/128+.5)!=np.floor(raw/128+.5))
 return evm(adjusted,ref)+.0005*len(comp)-.00008*len(selected)+.000001*abs(float(np.mean(err+delta)))+.00004*crossing

def compensation(chosen):
 by={}
 for i in chosen:by.setdefault(slots[i][0],[]).append(i)
 result=[]
 for c,ids in sorted(by.items()):
  if len(ids)<2 or len(result)>=8:continue
  current=proxy(chosen,result); best=None
  for x in ids:
   for y in ids:
    if x>=y:continue
    for op,b in [('OR',np.maximum(v[x],v[y])),('AND',v[x]*v[y])]:
     item=(c,b,op,(slots[x][2],slots[y][2])); s=proxy(chosen,result+[item])
     if best is None or s<best[0]:best=(s,item)
  if best and best[0]<current:result.append(best[1])
 return result

def add(indices):
 selected=tuple(sorted(set(indices)))
 if not selected or len(selected)>24:return
 comp=compensation(selected); plans.append((proxy(selected,comp),selected,comp))
bycol={c:[i for i,s in enumerate(slots) if s[0]==c] for c in range(4,11)}
for k in range(1,25):
 if time.monotonic()>=deadline:break
 for group in (order[:k],order[4:4+k],order[8:8+k],sorted(order,key=lambda i:abs(float(np.mean(err*contributions[i]))))[:k],sorted(range(len(slots)),key=lambda i:(slots[i][0],slots[i][1]))[:k]):add(group)
 for c,group in bycol.items():
  if len(group)>=k:
   for ix in range(min(3,len(group)-k+1)):add(group[ix:ix+k])
 if k in (2,3,4,6,8,12,16,20,24):
  for restart in range(5):
   selected=rng.sample(range(len(slots)),min(k,len(slots)));add(selected)
   for i in rng.sample(selected,min(2,len(selected))):add([x for x in selected if x!=i])
beam=sorted(plans,key=lambda x:x[0])[:8]
for depth in range(2,8):
 if time.monotonic()>=deadline:break
 nextbeam=[]
 for _,selected,_ in beam:
  for i in order[:10]+rng.sample(range(len(slots)),min(5,len(slots))):
   if i in selected:continue
   t=tuple(sorted((*selected,i)));add(t);nextbeam.append(plans[-1])
 beam=sorted(nextbeam,key=lambda x:x[0])[:8]
plans.sort(key=lambda x:x[0]); chosen=[]
for k in (1,2,3,4,5,6,8,10,12,16,20,24):chosen.extend([p for p in plans if len(p[1])==k][:3])
chosen+=plans[:80]
archive=json.loads((ROOT/'generations/pareto_archive/archive.json').read_text());population=[r['objectives'] for r in archive['records']]
for p in (ROOT/'generations/10').glob('*.json'):
 try:
  x=json.loads(p.read_text());population.append(x['objectives']) if 'objectives' in x else None
 except (ValueError,KeyError):pass

def dominates(x,y):return all(a<=b for a,b in zip(x,y)) and any(a<b for a,b in zip(x,y))
def generate(selected,comp):
 by={}
 for i in selected:c,p,n=slots[i];by.setdefault(c,[]).append(p)
 text='        # Original parent (column, position) deletion, descending positions.\n'
 for c,positions in sorted(by.items()):
  for p in sorted(positions,reverse=True):text+=f'        del columns[{c}][{p}]\n'
 for c,b,op,(n,m) in comp:text+=f'        columns[{c}].append(self._{op.lower()}({n}, {m}))  # shared retained observations\n'
 return source.replace(anchor,text+anchor)
manifest={'start':start,'deadline':deadline,'seed':seed,'parent':{'gate_cost':parent.gatecost().total,'evm_db':-57.61668813404249,'partial_product_count':90,'screen_evm':parent_screen},'original_slots':[{'column':c,'position':p,'node':n,'mean':float(v[i].mean())} for i,(c,p,n) in enumerate(slots)],'trials':[]}
(HERE/'search_manifest.json').write_text(json.dumps(manifest,indent=2));best=None;seen=set()
for priority,selected,comp in chosen:
 if len(manifest['trials'])>=80 or time.monotonic()>=deadline or deadline-time.monotonic()<65:break
 key=(selected,tuple((c,op,obs) for c,b,op,obs in comp))
 if key in seen:continue
 seen.add(key);tid=len(manifest['trials']);td=HERE/f'trial_{tid:03d}';td.mkdir(exist_ok=True);path=td/'candidate.py';path.write_text(generate(selected,comp))
 record={'trial':tid,'proxy':priority,'removed':[[slots[i][0],slots[i][1]] for i in selected],'observations':[list(obs) for c,b,op,obs in comp],'compensation':[{'column':c,'operator':op,'observations':list(obs)} for c,b,op,obs in comp],'source':str(path)}
 try:
  circ=load(path,f'wide_trial_{tid}').build_circuit();circ.validate();record['gate_cost']=circ.gatecost().total;record['partial_product_count']=circ.partial_product_count
  record['screen_evm']=evm(circ.simulate_many(small.tolist()),ref)
  if record['screen_evm'] < -57.48 and record['gate_cost']<1000 and deadline-time.monotonic()>58:
   vr=(large[:,0]*large[:,1]+large[:,2]*large[:,3]).astype(float)/128
   record['validation_evm']=evm(circ.simulate_many(large.tolist()),vr)
   if record['validation_evm'] < -57.55 and deadline-time.monotonic()>55:
    cmd=[sys.executable,str(ROOT/'eval.py'),str(path),'--stimulus-file',str(ROOT/'stimulus.npy')]
    r=subprocess.run(cmd,capture_output=True,text=True,timeout=min(105,max(1,deadline-time.monotonic()-6)))
    if r.returncode:raise RuntimeError(r.stderr)
    metrics=json.loads(r.stdout);record['complete_metrics']=metrics;obj=[record['gate_cost'],metrics['evm_db'],record['partial_product_count']];record['objectives']=obj
    record['eligible']=metrics['evm_db'] < -57.6 and not any(dominates(x,obj) or x==obj for x in population)
    if record['eligible'] and (best is None or dominates(obj,best['objectives']) or (not dominates(best['objectives'],obj) and obj[0]<best['objectives'][0])):best=record
  print('TRIAL',tid,'width',len(selected),'cost',record['gate_cost'],'evm',record.get('complete_metrics',{}).get('evm_db',record.get('validation_evm',record['screen_evm'])),'remaining',int(deadline-time.monotonic()),flush=True)
 except Exception as exc:record['failure']=repr(exc);print('FAILURE',tid,exc,flush=True)
 manifest['trials'].append(record);manifest['best']=best;(HERE/'search_manifest.json').write_text(json.dumps(manifest,indent=2))
print('SEARCH_END',len(manifest['trials']),'BEST',best and best['objectives'],'remaining',deadline-time.monotonic(),flush=True)
