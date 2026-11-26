"""Continue the fixed-budget search using actual rounded circuit output as proxy.

Each candidate is a real circuit; direct screening handles approximate carry stages
which invalidate arithmetic-only deletion estimates. Never resets the deadline.
"""
import json, time, importlib.util, random
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;R=H.parents[2]
d=json.loads((H/'deadline.json').read_text());deadline=d['deadline'];rng=random.Random(100009)
m=json.loads((H/'manifest.json').read_text());stim=np.load(R/'stimulus.npy',mmap_mode='r')
# Stratify uniformly across the full configured stimulus; no replacement samples.
idx=np.linspace(0,len(stim)-1,12288,dtype=np.int64)
v=stim[idx].tolist();v0=v[::16];v1=v[::4]
def load(path):
 s=importlib.util.spec_from_file_location('trial_candidate',path);mod=importlib.util.module_from_spec(s);s.loader.exec_module(mod);return mod.Candidate()
parent=load(H/'parent.py');a,b,c,d,z,o=parent.setup();cols=parent._product_columns(a,b,c,d,z,o)
source=(H/'parent.py').read_text();prefix,tail=source.split('    def _product_columns(self, a, b, c, d, zero, one):',1);old,suffix=tail.split('\ndef build_circuit():',1)
prefix+='    def _parent_product_columns(self, a, b, c, d, zero, one):'+old
suffix='\ndef build_circuit():'+suffix
slots=[(col,pos) for col in range(4,11) for pos in range(len(cols[col]))]
ref=np.array([(a*b+c*d)/128 for a,b,c,d in v]);p=load(H/'parent.py')._build_circuit()
def score(c,subset):
 raw=np.asarray(c.simulate_many(subset));reference=ref[::16] if len(subset)==len(v0) else ref[::4]
 return float(20*np.log10(np.linalg.norm(reference-np.floor(raw/128+.5))/np.linalg.norm(reference)))
print('baseline',score(p,v0),score(p,v1),flush=True)
def source_for(deletions,actions):
 lines=['    def _product_columns(self, a, b, c, d, zero, one):',
 '        """Delete original weighted slots; insert compensation before compression."""',
 '        columns = self._parent_product_columns(a, b, c, d, zero, one)',
 '        original = tuple(tuple(bucket) for bucket in columns)']
 for col,pos in sorted(deletions,reverse=True):lines.append(f'        del columns[{col}][{pos}]')
 for col,key,inv in actions:
  signal=('one' if key is None else (f'{key[0]}[{key[1]}]' if isinstance(key[0],str) else f'original[{key[0]}][{key[1]}]'))
  if inv:signal=f'self._not({signal})'
  lines.append(f'        columns[{col}].append({signal})')
 lines.append('        return columns')
 return prefix+'\n'.join(lines)+'\n'+suffix
# Gather prior breadth, selecting trials by circuit-observed score rather than the
# arithmetic proxy, then run deterministic backward elimination / hill climbing.
prior=sorted((t for t in m['trials'] if 'screen_evm_db' in t),key=lambda t:t['screen_evm_db'])
parents=prior[:8]+[t for t in prior if 3<=t['width']<=8][:5]
previous={tuple(map(tuple,t['removed_original_slots'])) for t in m['trials']}
queue=[]
for t in parents:
 ds=tuple(map(tuple,t['removed_original_slots']))
 for s in ds:
  if len(ds)>1:queue.append(tuple(x for x in ds if x!=s))
 for s in slots:
  if s not in ds and s[0]<=7 and len(ds)<9:queue.append(tuple(sorted(ds+(s,))))
for _ in range(40):
 ds=set(rng.choice(parents)['removed_original_slots'][i] for i in []) if False else set(map(tuple,rng.choice(parents)['removed_original_slots']))
 for _ in range(rng.randint(1,3)):
  if ds and rng.random()<.55:ds.remove(rng.choice(sorted(ds)))
  else:ds.add(rng.choice([s for s in slots if s[0]<=8]))
 if ds:queue.append(tuple(sorted(ds)))
queue=list(dict.fromkeys(q for q in queue if q and q not in previous and len(q)<=24))
# Always evaluate highly diverse sets before sampling neighborhood tails.
queue=sorted(queue,key=lambda q:(len(q),sum(c for c,p in q),q))
proposals=[]
for q in queue:
 if len(proposals)>=32:break
 if len(q)<=2 or rng.random()<.23:proposals.append(q)
trial_id=len(m['trials'])
for ds in proposals:
 if deadline-time.monotonic()<75 or trial_id>=80:break
 folder=H/f'trial_{trial_id:03d}';folder.mkdir(exist_ok=True)
 # Greedy compensation evaluation: probe cheap constants and retained semantic
 # observations, choosing rounded-output score and weighted gate cost jointly.
 actions=[];best_score=1e3;choices=[(k,None,False) for k in range(4,9)]
 for k in range(4,9):
  for sig in ('a','b','c','d'):
   for bit in (0,1,2):choices.append((k,(sig,bit),False))
 for step in range(min(3,max(1,len(ds)//2))):
  if deadline-time.monotonic()<90:break
  subset=rng.sample(choices,min(14,len(choices)))
  if step==0:subset=choices[:5]+subset
  found=None
  for act in subset:
   if deadline-time.monotonic()<80:break
   path=folder/'probe.py';path.write_text(source_for(ds,actions+[act]))
   try:
    circuit=load(path)._build_circuit()
    if circuit.gatecost().total>965.2 and circuit.partial_product_count>=91:continue
    val=score(circuit,v0)+0.0002*circuit.gatecost().total/965.2
    if val<best_score:found=(act,val)
   except Exception:continue
  if found is None:break
  actions.append(found[0]);best_score=found[1]
 path=folder/'candidate.py';path.write_text(source_for(ds,actions))
 rec={'id':trial_id,'width':len(ds),'removed_original_slots':ds,'compensation':actions,
      'observations':[str(x[1]) for x in actions],'path':str(path),'heuristic':'circuit-rounded-hill-climb','seed':100009}
 try:
  c=load(path)._build_circuit();c.validate();rec['gate_cost']=c.gatecost().total;rec['partial_product_count']=c.partial_product_count
  rec['screen_evm_db']=score(c,v0)
  if rec['screen_evm_db']<-57.4:
   rec['validation_evm_db']=score(c,v1)
   if rec['validation_evm_db']<-57.35:m['finalists'].append(rec.copy())
 except Exception as ex:rec['error']=repr(ex)
 m['trials'].append(rec);(H/'manifest.json').write_text(json.dumps(m,indent=2)+'\n')
 print('trial',trial_id,'width',len(ds),'cost',rec.get('gate_cost'),'evm',rec.get('validation_evm_db',rec.get('screen_evm_db')),flush=True)
 trial_id+=1
m['second_pass_stopped']=time.monotonic();(H/'manifest.json').write_text(json.dumps(m,indent=2)+'\n')
