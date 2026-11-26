"""Fixed-workload wide deletion search with original persistent deadline."""
import json,time,random,importlib.util,pathlib,sys
import numpy as np
ROOT=pathlib.Path('/home/guoliang/multiplier');DIR=ROOT/'experiments/12/candidate_g0012_0004';sys.path.insert(0,str(ROOT.parent))
deadline=json.loads((DIR/'deadline.json').read_text())['deadline'];seed=120004;rng=random.Random(seed)
source=(DIR/'parent.py').read_text();begin=source.index('    def _product_columns(self, a, b, c, d, zero, one):');end=source.index('\ndef build_circuit():',begin)
def load(p):
 spec=importlib.util.spec_from_file_location('trial_candidate',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
parent=load(DIR/'parent.py')
class Capture(parent.Candidate):
 def _compress_columns(self):self.original=[list(b) for b in self._columns];super()._compress_columns()
cap=Capture()._build_circuit();original=cap.original;slots=[(c,p,n) for c,b in enumerate(original[:11]) for p,n in enumerate(b) if n!=cap._zero];keys=[(c,p) for c,p,n in slots]
fixed=np.load(ROOT/'stimulus.npy',mmap_mode='r');infer=fixed[np.linspace(0,len(fixed)-1,4096,dtype=int)]
from tools.circuit_kit.circuit.simulation import _simulate_packed_values
nodes=set(n for c,p,n in slots)|set(cap.input_ids);values={n:np.empty(len(infer),dtype=np.int8) for n in nodes}
for off in range(0,len(infer),64):
 chunk=infer[off:off+64].tolist();packed=_simulate_packed_values(cap,chunk,input_width=9)
 for n in nodes:values[n][off:off+len(chunk)]=[(packed[n]>>j)&1 for j in range(len(chunk))]
base=np.asarray(cap.simulate_many(infer.tolist()),dtype=np.int64);reference=(infer[:,0]*infer[:,1]+infer[:,2]*infer[:,3]).astype(float)/128
slotvals=np.array([values[n].astype(np.int32)*(1<<c) for c,p,n in slots]);obs=[];seen=set()
for i,(c,p,n) in enumerate(slots):
 if n not in seen:obs.append(('slot',i,n));seen.add(n)
for i,n in enumerate(cap.input_ids):
 if n not in seen:obs.append(('input',i,n));seen.add(n)
manifest={'seed':seed,'start':json.loads((DIR/'deadline.json').read_text())['start'],'deadline':deadline,'original_columns':[[{'position':i,'node':n,'kind':cap.nodes[n].kind} for i,n in enumerate(b)] for b in original], 'parent':{'gate_cost':cap.gatecost().total,'partial_product_count':cap.partial_product_count,'evm_db':-57.99331559074916},'archive':[r['objectives'] for r in json.loads((ROOT/'generations/pareto_archive/archive.json').read_text())['records']],'trials':[]}
def proxy(ids,actions=()):
 delta=slotvals[list(ids)].sum(axis=0,dtype=np.int32) if ids else np.zeros(len(infer),dtype=np.int32)
 for c,kind,j in actions:delta=delta-(1<<c)*(1 if kind=='one' else values[obs[j][2]].astype(np.int32) if kind=='obs' else 1-values[obs[j][2]].astype(np.int32))
 err=np.floor((base-delta)/128+0.5)-reference
 return float(np.mean(err*err)+.0000001*np.var(delta)-.000004*len(ids)+.000002*len(actions))
def compensate(ids):
 deletion=slotvals[list(ids)].sum(axis=0,dtype=np.int32);err=np.floor((base-deletion)/128+0.5)-reference
 ranked=sorted(range(len(obs)),key=lambda j:abs(float(np.dot(err,values[obs[j][2]]))),reverse=True)[:20];deleted={keys[i] for i in ids};ranked=[j for j in ranked if obs[j][0]!='slot' or keys[obs[j][1]] not in deleted]
 choices=[(c,'one',-1) for c in range(6,11)]+[(c,'obs',j) for c in range(6,11) for j in ranked]+[(c,'not',j) for c in range(6,9) for j in ranked[:6]];acts=[];score=proxy(ids)
 for _ in range(5):
  if time.monotonic()>=deadline:break
  nxt=min((proxy(ids,acts+[a]),a) for a in choices if a not in acts)
  if nxt[0]>=score-1e-7:break
  score,a=nxt;acts.append(a)
 for a in acts.copy():
  tmp=acts.copy();tmp.remove(a)
  if proxy(ids,tmp)<=score+1e-7:acts=tmp;score=proxy(ids,tmp)
 return acts,score
def render(ids,acts):
 lines=['    def _product_columns(self, a, b, c, d, zero, one):','        """Explicit original slot deletion and retained-signal local compensation."""','        columns = self._product_columns_before_compensation(a,b,c,d,zero,one)','        del columns[3][1]','        del columns[3][0]','        columns[4].append(self._mux_xor(d[1],d[0],d[1],self._not(c[2]),self._and(d[0],c[3])))','        del columns[4][6]','        columns[4].append(one)','        del columns[4][1]','        columns[4].append(zero)','        del columns[4][6]','        observations = {}']
 for c,kind,j in acts:
  if kind=='one':continue
  typ,i,n=obs[j];expr=f'columns[{keys[i][0]}][{keys[i][1]}]' if typ=='slot' else f'{"abcd"[i//9]}[{i%9}]';lines.append(f'        observations[{j}] = {expr}')
 groups={}
 for i in ids:c,p=keys[i];groups.setdefault(c,[]).append(p)
 for c in sorted(groups):
  for p in sorted(groups[c],reverse=True):lines.append(f'        del columns[{c}][{p}]')
 for c,kind,j in acts:lines.append(f'        columns[{c}].append('+('one' if kind=='one' else f'observations[{j}]' if kind=='obs' else f'self._not(observations[{j}])')+')')
 lines.append('        return columns')
 return source[:begin]+'\n'.join(lines)+'\n'+source[end:]
def evaluate(c,idx):
 s=fixed[idx];raw=np.asarray(c.simulate_many(s.tolist()),dtype=float);ref=(s[:,0]*s[:,1]+s[:,2]*s[:,3]).astype(float)/128
 return float(20*np.log10(np.linalg.norm(np.floor(raw/128+0.5)-ref)/np.linalg.norm(ref)))
seeds=[(i,) for i in range(len(slots))]
for low in range(3,11):
 for width in range(2,9):
  v=tuple(i for i,(c,p,n) in enumerate(slots) if low<=c<low+width)
  if v:seeds.append(v[:24])
for n in set(n for c,p,n in slots):
 v=tuple(i for i,(c,p,u) in enumerate(slots) if n==u)
 if len(v)>1:seeds.append(v)
ranked=sorted(range(len(slots)),key=lambda i:abs(float(np.dot(np.floor(base/128+0.5)-reference,slotvals[i]))),reverse=True)
for k in (3,6,10,16,24):seeds.append(tuple(ranked[:k]))
for restart in range(24):
 cur={rng.randrange(len(slots))}
 for size in (3,5,8,12,16,20,24):
  if time.monotonic()>=deadline:break
  while len(cur)<size:
   pool=rng.sample([i for i in range(len(slots)) if i not in cur],min(12,len(slots)-len(cur)));cur.add(min(pool,key=lambda i:proxy(tuple(cur|{i}))))
  seeds.append(tuple(cur))
  if size>7:
   j=min(cur,key=lambda i:proxy(tuple(cur-{i})))
   if proxy(tuple(cur-{j}))<proxy(tuple(cur)):cur.remove(j)
bykey={}
for v in seeds:
 ids=tuple(sorted(set(v)))
 if 1<=len(ids)<=24 and ids not in bykey:bykey[ids]=proxy(ids)
ordered=sorted(bykey,key=lambda ids:bykey[ids]);selected=[]
for ceiling in (2,4,7,10,14,18,24):selected += [ids for ids in ordered if len(ids)<=ceiling and ids not in selected][:max(3,10-ceiling//3)]
for minimum in (12,16,20,24):selected += [ids for ids in ordered if len(ids)>=minimum and ids not in selected][:3]
prior_path=DIR/'manifest.json'
if prior_path.exists():
 previous=json.loads(prior_path.read_text());manifest['trials']=previous.get('trials',[])
selected=[selected[i] for i in (0,1,2,3,4,19,20,21,24,25,26,27,37,38,39,44,47,48,50,53,56) if i<len(selected)]
manifest['proxy_candidates']=len(bykey);(DIR/'manifest.json').write_text(json.dumps(manifest,indent=2))
for ids in selected[:max(0,80-len(manifest['trials']))]:
 if time.monotonic()+25>=deadline:break
 num=len(manifest['trials']);acts,score=compensate(ids)
 if time.monotonic()+25>=deadline:break
 trial=DIR/f'trial_{num:03d}';trial.mkdir(exist_ok=True);path=trial/'candidate.py';path.write_text(render(ids,acts))
 try:
  c=load(path).build_circuit();c.validate();cost=float(c.gatecost().total);count=c.partial_product_count;screen=evaluate(c,np.linspace(0,len(fixed)-1,8192,dtype=int))
  record={'trial':num,'deletions':[keys[i] for i in ids],'observations':[{'kind':obs[j][0],'index':obs[j][1]} for col,kind,j in acts if kind!='one'],'compensation':[{'column':col,'kind':kind,'observation':j if kind!='one' else None} for col,kind,j in acts],'proxy':score,'gate_cost':cost,'partial_product_count':count,'screen_evm_db':screen,'source':str(path)}
  if screen < -57.55 and cost<1010 and count<=94 and time.monotonic()+20<deadline:record['validation_evm_db']=evaluate(c,np.linspace(0,len(fixed)-1,65536,dtype=int))
 except Exception as exc:record={'trial':num,'deletions':[keys[i] for i in ids],'failure':repr(exc)}
 manifest['trials'].append(record);(trial/'record.json').write_text(json.dumps(record,indent=2));(DIR/'manifest.json').write_text(json.dumps(manifest,indent=2));print('trial',num,'deleted',len(ids),'cost',record.get('gate_cost'),'evm',record.get('screen_evm_db'),'validation',record.get('validation_evm_db'),flush=True)
print('SEARCH_DONE',len(manifest['trials']),'remaining',deadline-time.monotonic(),flush=True)
