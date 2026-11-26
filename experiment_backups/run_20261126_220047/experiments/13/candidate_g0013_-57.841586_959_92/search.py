"""Deterministic wide original-slot deletion search, fixed configured stimulus."""
import importlib.util,json,os,random,sys,time,subprocess
from pathlib import Path
import numpy as np
R=Path('/home/guoliang/multiplier'); E=R/'experiments/13/candidate_g0013_0008'; P=R/'generations/13/candidate_g0013_0008.py'; S=R/'stimulus.npy'
D=json.loads((E/'deadline.json').read_text()); DEADLINE=D['deadline']; SEED=731008; rng=random.Random(SEED)
source=P.read_text(); before=source[:source.index('    def _product_columns(self, a, b, c, d, zero, one):')]; after=source[source.index('\ndef build_circuit():'):]
manifest={'seed':SEED,'start':D['start'],'deadline':DEADLINE,'budget_seconds':1800,'stimulus':str(S),'trials':[]}
def remaining():return DEADLINE-time.monotonic()
def save():(E/'manifest.json').write_text(json.dumps(manifest,indent=2,default=float)+'\n')
def load(path):
 spec=importlib.util.spec_from_file_location('wide_'+str(time.time_ns()),path);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);return m
def make(ds,cs):
 bycol={}
 for c,p in ds:bycol.setdefault(c,[]).append(p)
 method='''    def _product_columns(self, a, b, c, d, zero, one):
        """Remove original column slots and append explicit local compensation.

        Original pre-compression positions are removed in reverse order.
        The parent compressor and output logic are preserved exactly.
        """
        columns = self._product_columns_before_compensation(a,b,c,d,zero,one)
        original = [tuple(column) for column in columns]
        for column, positions in '''+repr({c:sorted(v,reverse=True) for c,v in bycol.items()})+'''.items():
            for position in positions:
                del columns[column][position]
        for column, kind, refs in '''+repr(cs)+''':
            args = [original[c][p] for c,p in refs]
            if kind == 'ONE': node = one
            elif kind == 'COPY': node = args[0]
            elif kind == 'AND': node = self._and(*args)
            elif kind == 'OR': node = self._or(*args)
            elif kind == 'XOR': node = self._xor(*args)
            else: raise ValueError(kind)
            columns[column].append(node)
        return columns
'''
 return before+method+after
def subeval(circuit,rows):
 raw=np.array(circuit.simulate_many([tuple(map(int,row)) for row in rows]),dtype=np.float64)
 ref=(rows[:,0]*rows[:,1]+rows[:,2]*rows[:,3])/128
 mse=np.mean((ref-np.floor(raw/128+.5))**2)
 return float(20*np.log10(np.sqrt(mse/np.mean(ref**2))))
def call(tool,path):
 env=dict(os.environ,OPEN_QUESTION_SOLVER_ROOT='/home/guoliang/open_question_solver')
 p=subprocess.run([sys.executable,str(R/tool),str(path)]+(['--stimulus-file',str(S)] if tool=='eval.py' else []),env=env,capture_output=True,text=True,timeout=min(85,max(38,remaining()-3)),check=True)
 return json.loads(p.stdout)
def main():
 save(); parent=load(P).Candidate();a,b,c,d,z,o=parent.setup(); cols=parent._product_columns(a,b,c,d,z,o)
 assert sum(map(len,cols))==92
 (E/'original_columns.json').write_text(json.dumps({str(c):[{'position':p,'node':n,'kind':parent.nodes[n].kind} for p,n in enumerate(bucket)] for c,bucket in enumerate(cols)},indent=2)+'\n')
 manifest['parent']={**call('gate_cost.py',P),**call('eval.py',P)};save()
 stimulus=np.load(S,mmap_mode='r'); small=np.asarray(stimulus[::256],dtype=np.int64);large=np.asarray(stimulus[::32],dtype=np.int64)
 # Evaluate all original semantic signals on configured stimulus; no synthetic inputs.
 vectors=[None]*len(parent.nodes); ids=parent.input_ids
 inputs={n:(bus,bit) for bus,arr in enumerate((ids[:9],ids[9:18],ids[18:27],ids[27:])) for bit,n in enumerate(arr)}
 for i,n in enumerate(parent.nodes):
  k=n.kind; x=[vectors[j] for j in n.inputs]
  if k=='ZERO':vectors[i]=np.zeros(len(small),dtype=np.bool_)
  elif k=='ONE':vectors[i]=np.ones(len(small),dtype=np.bool_)
  elif k.startswith('IN_'):
   bus,bit=inputs[i];vectors[i]=((small[:,bus]>>bit)&1).astype(np.bool_)
  elif k=='NOT':vectors[i]=~x[0]
  elif k=='AND':vectors[i]=x[0]&x[1]
  elif k=='OR':vectors[i]=x[0]|x[1]
  elif k=='XOR':vectors[i]=x[0]^x[1]
  elif k=='MUX_XOR':vectors[i]=x[4]^((x[0]&x[1])|(x[2]&x[3]))
  else:raise ValueError(k)
 slots={(c,p):vectors[n] for c in range(11) for p,n in enumerate(cols[c])}
 # Approximate signed weighted loss and variance, observable boundary risk, and cost saving.
 rankings=[]
 for (c,p),v in slots.items():
  w=(1<<c)/128;prob=float(v.mean()); effective=w if c>=6 else w*.25
  score=(.2 if parent.nodes[cols[c][p]].kind in ('ONE','ZERO') else 1)/(0.02+effective*(prob+np.sqrt(prob*(1-prob))))
  rankings.append((score,(c,p)))
 rankings.sort(reverse=True);rank=[slot for score,slot in rankings]
 manifest['ranking']=[{'slot':slot,'score':score} for score,slot in rankings];save()
 seen=set();proposals=[]
 def propose(ds,tag,cs=()):
  ds=tuple(sorted(set(ds)));cs=tuple(cs)
  if not ds or len(ds)>24 or len(cs)>8:return
  key=(ds,cs)
  if key not in seen:seen.add(key);proposals.append((ds,cs,tag))
 for k in (1,2,3,4,5,6,8,10,12,16,20,24):
  propose(rank[:k],'greedy');propose([s for s in rank if s[0]>=6][:k],'weighted-beam')
 for c in range(11):
  for k in (1,2,3,4,6,8):propose([(c,p) for p in range(min(k,len(cols[c])))],'contiguous')
 bynode={}
 for c in range(11):
  for p,n in enumerate(cols[c]):bynode.setdefault(n,[]).append((c,p))
 for group in bynode.values():
  if len(group)>1:propose(group[:24],'same-node')
 for j in range(20):
  pool=rank[j:j+24:2]
  for k in (2,4,8,12):propose(pool[:k],'sparse')
 for j in range(40):
  ds=rng.sample(rank[:min(len(rank),40+j)],rng.choice((2,3,4,6,8,12,16,20,24)))
  propose(ds,'restart');propose(ds[:len(ds)//2],'backward')
 for ds,cs,tag in list(proposals[:120]):
  for c,p in ds[:2]:
   if c in (6,7,8,9,10):
    propose(ds,tag+'-copy',((c,'COPY',((c,p),)),))
    propose(ds,tag+'-one',((c,'ONE',()),))
  for i,(c,p) in enumerate(ds[:-1]):
   e,q=ds[i+1]
   if c==e and c>=6:
    for op in ('AND','OR','XOR'):propose(ds,tag+'-'+op,((c,op,((c,p),(e,q))),))
 def priority(item):
  ds,cs,_=item
  shift=np.zeros(len(small),dtype=np.float64)
  for c,p in ds:shift-=(1<<c)*slots[c,p]
  for c,k,refs in cs:
   if k=='ONE':v=np.ones(len(small),dtype=bool)
   elif k=='COPY':v=slots[refs[0]]
   elif k=='AND':v=slots[refs[0]]&slots[refs[1]]
   elif k=='OR':v=slots[refs[0]]|slots[refs[1]]
   elif k=='XOR':v=slots[refs[0]]^slots[refs[1]]
   shift+=(1<<c)*v
  return float(np.std(shift)/128+abs(np.mean(shift))/128+len(cs)*.025-len(ds)*.005)
 # Spread sizes early, then run proxy-selected greedy and random restarts.
 ordered=sorted(proposals,key=priority)
 prefix=[]
 for size in (1,2,3,4,6,8,12,16,20,24):
  picks=[x for x in ordered if len(x[0])==size and not x[1]]
  if picks:prefix.append(picks[0])
 ordered=prefix+[x for x in ordered if x not in prefix]
 best=None
 for ds,cs,tag in ordered:
  if len(manifest['trials'])>=80 or remaining()<85:break
  idx=len(manifest['trials']);directory=E/f'trial_{idx:03d}';directory.mkdir(exist_ok=True);path=directory/'candidate.py';path.write_text(make(ds,cs))
  entry={'index':idx,'deletions':ds,'compensation':cs,'observations':[r for _,_,refs in cs for r in refs],'seed':SEED,'tag':tag,'proxy':priority((ds,cs,tag)),'path':str(path)}
  try:
   circuit=load(path).build_circuit();entry['gate_cost']=circuit.gatecost().total;entry['partial_product_count']=circuit.partial_product_count
   entry['screen_evm']=subeval(circuit,small)
   if entry['screen_evm'] < -57.47 and entry['gate_cost'] <=959 and remaining()>75:
    entry['validation_evm']=subeval(circuit,large)
    if entry['validation_evm'] < -57.53 and remaining()>65:
     entry['full_metrics']=call('eval.py',path)
     if entry['full_metrics']['evm_db'] < -57.6 and entry['gate_cost']<959 and entry['partial_product_count']<=92:
      if best is None or (entry['gate_cost'],entry['full_metrics']['evm_db'],entry['partial_product_count'])<(best['gate_cost'],best['full_metrics']['evm_db'],best['partial_product_count']):best=entry
  except Exception as exc:entry['error']=repr(exc)
  manifest['trials'].append(entry);manifest['best']=best;(directory/'result.json').write_text(json.dumps(entry,indent=2)+'\n');save()
 manifest['best']=best;manifest['search_stop_monotonic']=time.monotonic();save()
if __name__=='__main__':main()
