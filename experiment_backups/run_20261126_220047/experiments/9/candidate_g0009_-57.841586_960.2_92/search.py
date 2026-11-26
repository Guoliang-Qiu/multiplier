"""Deterministic bounded search; persisted original deadline."""
import sys,json,time,random,pathlib,subprocess,importlib.util
import numpy as np
ROOT=pathlib.Path('/home/guoliang/multiplier');EXP=ROOT/'experiments/9/candidate_g0009_0002'
sys.path.insert(0,'/home/guoliang/open_question_solver')
from tools.circuit_kit.circuit.multiplier.tap2_9bit_multiplier import _simulate_packed_values
sys.path.insert(0,str(ROOT))
import eval as ev
clock=json.loads((EXP/'deadline.json').read_text());deadline=clock['deadline'];rng=random.Random(clock['seed'])
parent=(EXP/'parent.py').read_text(); samples=ev.load_stimulus(ROOT/'stimulus.npy',num_inputs=4)
front=[r['objectives'] for r in json.loads((ROOT/'generations/pareto_archive/archive.json').read_text())['records']]
def load(path,name):
 spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod);return mod
p=load(EXP/'parent.py','wide_parent').Candidate();a,b,c,d,z,o=p.setup();cols=p._product_columns(a,b,c,d,z,o)
slots=[(col,pos,node) for col, bucket in enumerate(cols[:11]) for pos,node in enumerate(bucket) if col>=4 and node not in (z,o)]
small=samples[::256].tolist();large=samples[::32].tolist();p._columns=cols;p.partial_product_count=sum(map(len,cols));p._compress_columns();p._build_outputs();ref=np.asarray(p.simulate_many(small),dtype=np.int64)
s=np.asarray(small,dtype=np.int64);truth=(s[:,0]*s[:,1]+s[:,2]*s[:,3])/128.;base=np.mean((truth-np.floor(ref/128+.5))**2)
values={k:[] for k in ((c,i) for c,i,n in slots)}
for off in range(0,len(small),64):
 sub=small[off:off+64];packed=_simulate_packed_values(p,sub,input_width=9)
 for col,pos,node in slots:values[col,pos].extend((packed[node]>>j)&1 for j in range(len(sub)))
values={k:np.asarray(v,dtype=np.int64)*(1<<k[0]) for k,v in values.items()}
impact={k:float(np.mean((truth-np.floor((ref-v)/128+.5))**2)-base) for k,v in values.items()};rank=sorted(values,key=lambda k:(impact[k],k))
manifest={'start':clock,'parent':{'gate_cost':960.2,'partial_product_count':92},'original_column_sizes':[len(x) for x in cols],'slot_impacts':[(list(k),impact[k]) for k in rank],'archive_objectives':front,'seed':clock['seed'],'trials':[]}
(EXP/'manifest.json').write_text(json.dumps(manifest,indent=2))
old='        del columns[4][1]\n        # Capture Booth selector signals, not scheduling-dependent gate IDs.\n        g_0 = self._and(self._not(self._and(b[3], self._or(b[1], b[2]))),\n                        self._or(b[3], self._and(b[1], b[2])))\n        g_1 = self._xor(b[1], b[2])\n        columns[4].append(self._or(g_0, g_1))\n        return columns'
assert old in parent
def render(ds,cs):
 lines=['        # Original (column, position) deletions, descending per column.','        original = [tuple(bucket) for bucket in columns]']
 lines += [f'        del columns[{c}][{i}]' for c,i in sorted(ds,reverse=True)]
 for col,mode,obs in cs:
  expr='one' if mode=='one' else f'original[{obs[0]}][{obs[1]}]'
  if mode=='not':expr=f'self._not({expr})'
  lines.append(f'        columns[{col}].append({expr})')
 lines.append('        return columns')
 return parent.replace(old,'\n'.join(lines)).replace('"""Generate partial products, remove selected slots and append G(X)."""','"""Generate partial products; locally delete and compensate original slots."""')
def proxy(ds,cs):
 delta=sum((values[k] for k in ds),np.zeros(len(small),dtype=np.int64))
 for col,mode,obs in cs:
  bit=1 if mode=='one' else values[obs]//(1<<obs[0]);bit=(1-bit if mode=='not' else bit);delta-=bit*(1<<col)
 return float(np.mean((truth-np.floor((ref-delta)/128+.5))**2))
def compensate(ds):
 cs=[];score=proxy(ds,cs)
 candidates=[(col,'one',None) for col in range(4,13)]
 candidates += [(col,mode,k) for col in range(4,12) for k in rank[:14] if k not in ds for mode in ('signal','not')]
 for _ in range(min(8,max(1,len(ds)//2))):
  if time.monotonic()>deadline-85:break
  options=sorted((proxy(ds,cs+[x])+0.000002*(len(cs)+1),x) for x in candidates if x not in cs)
  if not options or options[0][0]>=score-0.000002:break
  cs.append(options[0][1]);score=proxy(ds,cs)
 return cs,score
sets=[];seen=set()
def add(ds):
 ds=tuple(sorted(set(ds)))
 if ds and len(ds)<=24 and ds not in seen:seen.add(ds);sets.append(ds)
for n in (1,2,3,4,6,8,10,12,16,20,24):
 add(rank[:n]);add(rank[1:n+1]);add(rank[::2][:n]);
 for start in (4,5,6,7,8):add([k for k in rank if start<=k[0]<=start+2][:n])
for _ in range(80):
 n=rng.choice((3,5,8,12,16,20,24));add(rng.sample(rank[:min(len(rank),35+n)],min(n,len(rank))))
sets.sort(key=lambda ds:(proxy(ds,[])-0.00002*len(ds),len(ds)))
trials=EXP/'trials';trials.mkdir(exist_ok=True)
for ds in sets:
 if len(manifest['trials'])>=80 or time.monotonic()>deadline-95:break
 cs,ps=compensate(ds)
 if time.monotonic()>deadline-85:break
 idx=len(manifest['trials']);td=trials/f'{idx:03d}';td.mkdir(exist_ok=True);path=td/'candidate.py';path.write_text(render(ds,cs))
 try:
  c=load(path,f'wide_{idx}').build_circuit();c.validate();cost=c.gatecost().total;count=c.partial_product_count
  smallmet=ev._tap2_metrics(c.simulate_many(small),*s.T)
  r={'index':idx,'deletions':[list(k) for k in ds],'compensation':[(col,mode,list(obs) if obs else None) for col,mode,obs in cs],'proxy_mse':ps,'cost':cost,'slots':count,'small_evm':smallmet['evm_db'],'source':str(path)}
  if smallmet['evm_db']<-57.3 and cost<970 and time.monotonic()<deadline-75:
   lm=ev._tap2_metrics(c.simulate_many(large),*np.asarray(large,dtype=np.int64).T);r['large_evm']=lm['evm_db']
   if lm['evm_db']<-57.62 and not any(x[0]<=cost and x[1]<=lm['evm_db']-.07 and x[2]<=count for x in front) and time.monotonic()<deadline-60:
    proc=subprocess.run([sys.executable,str(ROOT/'eval.py'),str(path),'--stimulus-file',str(ROOT/'stimulus.npy')],capture_output=True,text=True,timeout=min(105,deadline-time.monotonic()-20))
    if proc.returncode==0:
     r['full']=json.loads(proc.stdout);r['eligible']=r['full']['evm_db']<-57.6 and not any(x[0]<=cost and x[1]<=r['full']['evm_db'] and x[2]<=count for x in front)
    else:r['error']=proc.stderr[-1000:]
  manifest['trials'].append(r);(td/'metrics.json').write_text(json.dumps(r,indent=2));(EXP/'manifest.json').write_text(json.dumps(manifest,indent=2));print(idx,len(ds),len(cs),cost,count,round(smallmet['evm_db'],4),r.get('large_evm'),r.get('full',{}).get('evm_db'),flush=True)
 except Exception as ex:
  manifest['trials'].append({'index':idx,'error':repr(ex),'deletions':[list(k) for k in ds]});(EXP/'manifest.json').write_text(json.dumps(manifest,indent=2));print('failed',idx,repr(ex),flush=True)
print('SEARCH COMPLETE',len(manifest['trials']),'remaining',deadline-time.monotonic(),flush=True)
