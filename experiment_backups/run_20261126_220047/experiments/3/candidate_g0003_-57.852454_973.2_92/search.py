"""Deterministic, bounded heuristic search on the fixed external workload."""
import importlib.util
import json
from pathlib import Path
import random
import time
import numpy as np

ROOT=Path('/home/guoliang/multiplier')
HERE=ROOT/'experiments/3/candidate_g0003_0000'
start=time.monotonic()
deadline=start+30*60
SEED=30771
rng=random.Random(SEED)
source=(HERE/'parent.py').read_text()
spec=importlib.util.spec_from_file_location('parent',HERE/'parent.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
p=m.Candidate();a,b,c,d,z,o=p.setup();cols=p._product_columns(a,b,c,d,z,o)
slots=[(k,i) for k in range(4,11) for i,n in enumerate(cols[k]) if n not in (z,o)]
print('start',start,'deadline',deadline,'layout',[len(v) for v in cols],flush=True)
work=np.load(ROOT/'stimulus.npy',mmap_mode='r')
index=np.random.default_rng(SEED).choice(len(work),32768,replace=False)
small=np.asarray(work[index[:4096]],dtype=np.int64)
large=np.asarray(work[index],dtype=np.int64)
# Evaluate retained semantic node values on exactly the fixed workload subset.
values=[None]*len(p.nodes);values[z]=np.zeros(len(small),dtype=np.uint8);values[o]=np.ones(len(small),dtype=np.uint8)
for bus,ids in enumerate((a,b,c,d)):
 for bit,n in enumerate(ids):values[n]=((small[:,bus]>>bit)&1).astype(np.uint8)
for n,node in enumerate(p.nodes):
 if values[n] is not None:continue
 x=[values[j] for j in node.inputs]
 if node.kind=='AND':values[n]=x[0]&x[1]
 elif node.kind=='OR':values[n]=x[0]|x[1]
 elif node.kind=='NOT':values[n]=1-x[0]
 elif node.kind=='XOR':values[n]=x[0]^x[1]
 elif node.kind=='MUX_XOR':values[n]=x[4]^((x[0]&x[1])|(x[2]&x[3]))
 else:raise ValueError(node.kind)
weighted={key:values[cols[key[0]][key[1]]].astype(np.float64)*2**key[0] for key in slots}
# Include cheap shared input observations and all original column slots.
features=[(f'cols[{k}][{i}]',values[cols[k][i]].astype(np.float64),cols[k][i]) for k,i in slots]
features += [(f'{bus}[{bit}]',values[n].astype(np.float64),n) for bus,ids in zip(('a','b','c','d'),(a,b,c,d)) for bit,n in enumerate(ids)]
manifest={'seed':SEED,'budget_seconds':1800,'start_monotonic':start,'deadline_monotonic':deadline,'parent_gate_cost':973.2,'parent_evm_db':-57.852453944355204,'parent_slots':92,'layout':[len(v) for v in cols],'trials':[]}
(HERE/'manifest.json').write_text(json.dumps(manifest,indent=2))
trials=HERE/'trials';trials.mkdir(exist_ok=True)

def compensate(deletion):
 residual=np.sum([weighted[key] for key in deletion],axis=0)
 actions=[]
 for step in range(min(8,max(1,len(deletion)//2))):
  if time.monotonic()>=deadline:break
  best=(0,None,None,None)
  for expr,v,node in features:
   if expr.startswith('cols[') and node in [cols[k][i] for k,i in deletion]:continue
   for k in range(4,12):
    delta=(2**k)*v
    gain=2*np.dot(residual,delta)-np.dot(delta,delta)-5000
    if gain>best[0]:best=(gain,expr,k,delta)
  if best[1] is None:break
  _,expr,k,delta=best;actions.append((k,expr));residual-=delta
 return actions,float(np.mean(residual**2)),float(np.mean(residual)),float(np.mean(np.abs(residual)>64))

def generate(deletion,actions):
 observed=sorted({expr for _,expr in actions if expr.startswith('cols[')})
 snippet=''.join(f'        _obs{i} = {expr}\n' for i,expr in enumerate(observed))
 snippet+='        # Original weighted slots, indexed before compression, removed backwards.\n'
 for k,i in sorted(deletion,reverse=True):snippet+=f'        del cols[{k}][{i}]\n'
 snippet+='        # Local Boolean compensation; original compressor and output untouched.\n'
 for k,expr in actions:snippet+=f'        cols[{k}].append({("_obs"+str(observed.index(expr))) if expr in observed else expr})\n'
 return source.replace('        return cols\n\n    def _compress_columns',snippet+'        return cols\n\n    def _compress_columns')

# Seeded contiguous, sparse, same-node repeated-use, bias-ranked, and random
# patterns; greedy deletion expansion, backward removal, and beam ranking.
sets=[]
for k in range(4,11):
 group=[x for x in slots if x[0]==k]
 sets += [group[:n] for n in (1,2,3,5,8) if n<=len(group)]
for stride in (2,3,4):sets += [slots[i::stride][:n] for i in range(stride) for n in (4,8,12,20)]
for node in set(cols[k][i] for k,i in slots):
 group=[x for x in slots if cols[x[0]][x[1]]==node]
 if len(group)>1:sets.append(group)
ranked=sorted(slots,key=lambda x:(np.mean(weighted[x]),x))
sets += [ranked[:n] for n in (2,4,6,8,12,16,20,24)]
for restart in range(32):
 if time.monotonic()>=deadline:break
 current=rng.sample(slots,min(24,rng.choice((2,4,6,8,12,16,20,24))))
 sets.append(current)
 if len(current)>3:sets.append(current[:-rng.randint(1,3)])
scored=[];seen=set()
for candidate in sets:
 if time.monotonic()>=deadline:break
 deletion=tuple(sorted(set(candidate)))
 if not deletion or len(deletion)>24 or deletion in seen:continue
 seen.add(deletion)
 actions,mse,bias,boundary=compensate(deletion)
 proxy=mse+.3*bias*bias+2000*boundary+250*len(actions)-120*len(deletion)
 scored.append((proxy,deletion,actions,mse,bias,boundary))
scored.sort(key=lambda x:x[0])
selection=[]
for size in (1,2,3,4,6,8,12,16,20,24):selection += [x for x in scored if size//2<len(x[1])<=size][:5]
selection += scored[:20]
seen=set()
for score,deletion,actions,mse,bias,boundary in selection:
 if time.monotonic()>=deadline or len(manifest['trials'])>=80:break
 if deletion in seen:continue
 seen.add(deletion);i=len(manifest['trials']);path=trials/f'trial_{i:03d}.py';path.write_text(generate(deletion,actions))
 entry={'id':i,'deletion_slots':deletion,'observations':sorted({expr for _,expr in actions}),'compensation':actions,'proxy':score,'residual_mse':mse,'residual_bias':bias,'boundary_rate':boundary,'seed':SEED}
 try:
  spec=importlib.util.spec_from_file_location('trial',path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
  circuit=mod.build_circuit();circuit.validate();cost=circuit.gatecost().total
  raw=np.asarray(circuit.simulate_many(small.tolist()));reference=small[:,0]*small[:,1]+small[:,2]*small[:,3]
  err=reference/128-np.floor(raw/128+.5)
  evm=float(20*np.log10(np.linalg.norm(err)/np.linalg.norm(reference/128)))
  entry.update(cost=cost,pp_count=circuit.partial_product_count,screen_evm_db=evm)
  if evm < -57.48 and (cost<973.2 or circuit.partial_product_count<92) and deadline-time.monotonic()>15:
   raw=np.asarray(circuit.simulate_many(large.tolist()));ref=large[:,0]*large[:,1]+large[:,2]*large[:,3]
   err=ref/128-np.floor(raw/128+.5)
   entry['validation_evm_db']=float(20*np.log10(np.linalg.norm(err)/np.linalg.norm(ref/128)))
 except Exception as exc:entry['failure']=repr(exc)
 manifest['trials'].append(entry);(HERE/'manifest.json').write_text(json.dumps(manifest,indent=2))
 print('trial',i,'removed',len(deletion),'comp',len(actions),'cost',entry.get('cost'),'evm',entry.get('screen_evm_db'),'validation',entry.get('validation_evm_db'),flush=True)
manifest['stop_monotonic']=time.monotonic();(HERE/'manifest.json').write_text(json.dumps(manifest,indent=2))
print('completed',len(manifest['trials']),'remaining',deadline-time.monotonic(),flush=True)
