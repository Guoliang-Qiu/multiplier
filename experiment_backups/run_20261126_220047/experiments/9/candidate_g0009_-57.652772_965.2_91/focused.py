"""Deterministic second-pass search on original deadline, focused on viable corrections."""
import json, time, random, importlib.util, sys, os, subprocess
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent; R=H.parents[2]
sys.path[:0]=[str(R),'/home/guoliang/open_question_solver',str(H)]
from search import check,remaining
from eval import load_stimulus
M=json.loads((H/'manifest.json').read_text()); source=(H/'parent.py').read_text();stim=R/'stimulus.npy'
spec=importlib.util.spec_from_file_location('parent_focus',H/'parent.py'); module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
p=module.Candidate();a,b,c,d,z,o=p.setup();columns=p._product_columns(a,b,c,d,z,o)
samples=load_stimulus(stim,num_inputs=4); ix=np.arange(0,len(samples),131)[:8192]; s=samples[ix]; N=len(s)
v=[None]*len(p.nodes)
for i,node in enumerate(p.nodes):
 k=node.kind
 if k=='ZERO':x=np.zeros(N,dtype=np.int32)
 elif k=='ONE':x=np.ones(N,dtype=np.int32)
 elif k.startswith('IN_'):
  bus='ABCD'.index(k[-1]);x=((s[:,bus] >> (i-p.input_ids[bus*9]))&1).astype(np.int32)
 else:
  t=[v[j] for j in node.inputs]
  if k=='AND':x=t[0]&t[1]
  elif k=='OR':x=t[0]|t[1]
  elif k=='XOR':x=t[0]^t[1]
  elif k=='NOT':x=1^t[0]
  else:x=t[4]^((t[0]&t[1])|(t[2]&t[3]))
 v[i]=x
base=np.array(module.build_circuit().simulate_many(s.tolist()),dtype=np.int32)
ref=(s[:,0]*s[:,1]+s[:,2]*s[:,3])/128
keys=[(c,j) for c in range(4,11) for j,n in enumerate(columns[c]) if n not in (z,o)]
def score(delta):return float(np.mean((ref-np.floor((base+delta)/128+.5))**2))
base_score=score(0); print('baseline mse',base_score,'remaining',remaining(),flush=True)
seen={tuple(map(tuple,r['deleted'])) for r in M['trials']}
# Available compensation observations: retained slot signals and input bits; paired same-column XOR/OR/AND predicates.
obs=list(dict.fromkeys(n for c in range(4,11) for n in columns[c] if n not in (z,o)))+p.input_ids[:]
obs=list(dict.fromkeys(obs)); vectors={key:v[columns[key[0]][key[1]]]*(1<<key[0]) for key in keys}
rng=random.Random(901)
def correction(deleted):
 delta=-sum((vectors[k] for k in deleted),np.zeros(N,dtype=np.int32))
 deleted_nodes={columns[c][j] for c,j in deleted};retained=[n for n in obs if n not in deleted_nodes or n in p.input_ids]
 # rank only promising correction: constants, existing signals and simple shared predicates.
 opts=[]
 for col in range(4,11):
  for n in retained:
   for invert in (False,True):
    x=(1-v[n]) if invert else v[n]
    opts.append((score(delta+(1<<col)*x),col,n,invert,x))
  opts.append((score(delta+(1<<col)),col,o,False,v[o]))
 opts.sort(key=lambda x:x[0]); best=score(delta)
 solutions=[(best,[])]
 for obj,col,n,inv,x in opts[:3]:
  solutions.append((obj,[(col,n,inv)]))
  if obj>=base_score*.99:continue
  # coordinate descent for a second correction across all columns.
  for col2 in range(4,11):
   for n2 in retained[:80]:
    for inv2 in (False,True):
     y=(1-v[n2]) if inv2 else v[n2]
     val=score(delta+(1<<col)*x+(1<<col2)*y)
     if val<base_score*1.08:solutions.append((val,[(col,n,inv),(col2,n2,inv2)]))
 solutions.sort(key=lambda x:(x[0]+len(x[1])*.0001,len(x[1])))
 return solutions[:2]
def render(deleted,cor):
 edits='\n'.join(f'        del columns[{c}][{j}]' for c,j in sorted(deleted,reverse=True))
 edits+='\n'+'\n'.join(f'        columns[{col}].append({"self._not("+str(n)+")" if inv else "one" if n==o else str(n)})' for col,n,inv in cor)
 return source.replace('        return columns\n\ndef build_circuit():',edits+'\n        return columns\n\ndef build_circuit():')
# Prioritize columns five/six, then seven through ten; large sets follow only if small survive.
ideas=[]
for key in keys: ideas.append((key,))
for col in range(4,11):
 group=[k for k in keys if k[0]==col]
 for i,k in enumerate(group):
  for other in group[i+1:]:ideas.append(tuple(sorted((k,other))))
for k in keys:
 for other in keys:
  if k<other and abs(k[0]-other[0])==1 and k[0]<=7:ideas.append((k,other))
ranked=[]
for idea in ideas:
 check()
 deleted=tuple(sorted(idea))
 if deleted in seen:continue
 raw=-sum((vectors[k] for k in deleted),np.zeros(N,dtype=np.int32))
 quick=score(raw)
 if quick>base_score*1.5 and len(deleted)>1:continue
 ranked.append((quick,deleted))
ranked.sort(key=lambda item:item[0])
for proxy,deleted in ranked:
 if len(M['trials'])>=80 or remaining()<95:break
 check()
 solutions=correction(deleted)
 for objective,cor in solutions[:1]:
  if len(M['trials'])>=80 or remaining()<95:break
  directory=H/f'trial_{len(M["trials"]):03d}';directory.mkdir(exist_ok=True)
  path=directory/'candidate.py';path.write_text(render(deleted,cor))
  try:
   spec=importlib.util.spec_from_file_location('focus_trial',path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
   circuit=m.build_circuit();circuit.validate(); cost=float(circuit.gatecost().total)
   raw=np.asarray(circuit.simulate_many(s.tolist()));subset=float(np.mean((ref-np.floor(raw/128+.5))**2))
   row={'source':str(path),'deleted':[list(x) for x in deleted],'observations':[n for col,n,inv in cor if n!=o], 'compensation':[{'column':col,'node':n,'invert':inv} for col,n,inv in cor], 'proxy_score':objective,'subset_mse':subset,'gate_cost':cost,'partial_product_count':circuit.partial_product_count}
   if subset<=base_score*1.12 and (cost<965.2 or circuit.partial_product_count<91):
    idx=np.arange(0,len(samples),29)[:36229];validation=samples[idx];rv=np.asarray(circuit.simulate_many(validation.tolist()));refs=(validation[:,0]*validation[:,1]+validation[:,2]*validation[:,3])/128
    row['validation_mse']=float(np.mean((refs-np.floor(rv/128+.5))**2))
    if row['validation_mse']<=base_score*1.06 and remaining()>65:
     env=dict(os.environ,PYTHONPATH='/home/guoliang/open_question_solver')
     proc=subprocess.run([sys.executable,str(R/'eval.py'),str(path),'--stimulus-file',str(stim)],env=env,capture_output=True,text=True,timeout=min(60,remaining()-5))
     if proc.returncode==0:
      row['full']=json.loads(proc.stdout)
      objectives=(cost,row['full']['evm_db'],circuit.partial_product_count)
      archive=json.loads((R/'generations/pareto_archive/archive.json').read_text())['records']
      if objectives[1]<-57.6 and not any(all(x<=y for x,y in zip(r['objectives'],objectives)) for r in archive):
       if M['best'] is None or cost<M['best']['gate_cost']:M['best']=row
     else:row['evaluation_error']=proc.stderr
   M['trials'].append(row);(directory/'result.json').write_text(json.dumps(row,indent=2)+'\n');(H/'manifest.json').write_text(json.dumps(M,indent=2)+'\n')
   print('trial',len(M['trials']),'deleted',deleted,'cost',cost,'slots',circuit.partial_product_count,'mse',subset,'full',row.get('full',{}).get('evm_db'),flush=True)
  except Exception as e:
   M['trials'].append({'deleted':[list(x) for x in deleted],'error':repr(e)});(H/'manifest.json').write_text(json.dumps(M,indent=2)+'\n')
print('finished',len(M['trials']),'remaining',remaining(),'best',M['best'],flush=True)
