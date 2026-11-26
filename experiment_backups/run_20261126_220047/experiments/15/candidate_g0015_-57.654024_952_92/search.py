"""Bounded deterministic wide deletion search; only fixed external stimulus is used.

The proxy is a signed weighted-slot arithmetic approximation, NOT an EVM proof.
Every reported finalist is verified by workspace gate_cost.py and eval.py.
"""
import json, time, itertools, random, subprocess, sys, shutil, os
from pathlib import Path
import importlib.util
import numpy as np

ROOT = Path('/home/guoliang/multiplier')
HERE = ROOT/'experiments/15/candidate_g0015_0004'
CLOCK = json.loads((HERE/'search_clock.json').read_text())
START, DEADLINE = CLOCK['start'], CLOCK['deadline']
PARENT = (HERE/'parent.py').read_text()
STIM = np.load(ROOT/'stimulus.npy', mmap_mode='r')
RNG = random.Random(150004)
SEED = 150004
ARCHIVE = [r['objectives'] for r in json.loads((ROOT/'generations/pareto_archive/archive.json').read_text())['records']]
MANIFEST = HERE/'manifest.json'
LOG = {'seed':SEED,'start':START,'deadline':DEADLINE,'parent':{'cost':952.0,'evm_db':-57.65402447296011,'slots':92},'trials':[], 'archive_objectives':ARCHIVE}

def remaining(): return DEADLINE-time.monotonic()
def save(): MANIFEST.write_text(json.dumps(LOG,indent=2)+'\n')
def load(path):
 spec=importlib.util.spec_from_file_location('search_candidate',path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod

def node_values(c, samples):
 v=[None]*len(c.nodes)
 for k,i in enumerate(c.input_ids):v[i]=((samples[:,k//9] >> (k%9)) & 1).astype(np.int64)
 for i,n in enumerate(c.nodes):
  if v[i] is not None:continue
  if n.kind=='ZERO':v[i]=np.zeros(len(samples),dtype=np.int64)
  elif n.kind=='ONE':v[i]=np.ones(len(samples),dtype=np.int64)
  elif n.kind=='NOT':v[i]=1-v[n.inputs[0]]
  elif n.kind=='AND':v[i]=v[n.inputs[0]] & v[n.inputs[1]]
  elif n.kind=='OR':v[i]=v[n.inputs[0]] | v[n.inputs[1]]
  elif n.kind=='XOR':v[i]=v[n.inputs[0]] ^ v[n.inputs[1]]
  elif n.kind=='MUX_XOR':
   a,b,d,e,f=(v[x] for x in n.inputs);v[i]=f ^ ((a&b)|(d&e))
  else:raise ValueError(n.kind)
 return v

# Inspect original parent layout before compression without manipulating graph after completion.
p=load(HERE/'parent.py').Candidate();a,b,c,d,z,o=p.setup();cols=p._product_columns_before_compensation(a,b,c,d,z,o)
del cols[4][1];cols[4].append(o)
LOG['original_columns']=[{'column':k,'node_ids':list(row),'kinds':[p.nodes[x].kind for x in row]} for k,row in enumerate(cols)]
BASE_SLOTS=sum(map(len,cols));assert BASE_SLOTS==92
small=np.asarray(STIM[::257],dtype=np.int64)
large=np.asarray(STIM[::33],dtype=np.int64)
v=node_values(p,small)
ref=(small[:,0]*small[:,1]+small[:,2]*small[:,3]).astype(np.float64)
original=load(HERE/'parent.py').build_circuit()
base_raw=np.array([sum(vv[x]*(1<<i) for i,x in enumerate(original.output_ids)) for vv in [node_values(original,small)]][0],dtype=np.int64)
base_raw-=((base_raw>>18)&1)*(1<<19)
# For a signed raw correction delta, predict actual rounded-error boundary crossings.
def approx_error(delta):
 rounded=np.floor((base_raw-delta)/128+0.5)
 err=ref/128-rounded
 return np.mean(err*err)

slots=[]
for k in range(0,11):
 for j,n in enumerate(cols[k]):
  if n==o or n==z:continue
  values=v[n]; weight=1<<k
  slots.append((k,j,n,values*weight,float(values.mean()),len([x for x in cols[k] if x==n])))
LOG['slot_statistics']=[{'slot':[k,j],'node':n,'weighted_mean':mu*(1<<k),'repeat':rep} for k,j,n,_,mu,rep in slots]
idx={ (s[0],s[1]):s for s in slots }
# Observations are retained semantic input and shared partial-product signals. No absent
# samples are treated as don't-cares: predicates retain their complete Boolean definitions.
obs=[]
for bus in (a,b,c,d):
 for bit in range(0,6):obs.append((f'input_{bus[0]}_{bit}',bus[bit],v[bus[bit]]))
for k,j,n,values,mu,rep in slots:
 if k<=8 and mu>.08:obs.append((f'slot_{k}_{j}',n,values))
# Repeated observations are deduplicated by node ID.
obs=list({n:(name,n,values) for name,n,values in obs}.values())

METHOD='''    def _product_columns(self, a, b, c, d, zero, one):
        """Delete original pre-compression slots and insert local weighted correction.

        All (column, position) coordinates refer to the frozen parent layout;
        descending positions preserve the identity of each original slot.
        The parent's compressor and output assembly are unchanged.
        """
        columns = self._product_columns_before_compensation(a, b, c, d, zero, one)
        del columns[4][1]
        columns[4].append(one)
        for col, positions in {deletions}.items():
            for position in sorted(positions, reverse=True):
                del columns[col][position]
        for col, bit in {corrections}:
            columns[col].append(bit)
        return columns

'''
PREFIX=PARENT[:PARENT.index('    def _product_columns(self, a, b, c, d, zero, one):')]
SUFFIX=PARENT[PARENT.index('def build_circuit():'):]

def source(deleted,actions):
 groups={}
 for k,j in deleted:groups.setdefault(k,[]).append(j)
 # Actions either a constant or an original parent slot, resolved from the
 # unmodified pre-compression layout before any deletions.
 action_src=[]
 for k,kind,arg in actions:
  if kind=='one':action_src.append((k,'one'))
  elif kind=='input':action_src.append((k,'(a, b, c, d)[%d][%d]'%arg))
  elif kind=='slot':action_src.append((k,'columns[%d][%d]'%arg))
 lines=['    def _product_columns(self, a, b, c, d, zero, one):',
 '        """Delete parent-layout partial products; add explicit local compensation.','',
 '        All slot positions refer to frozen original pre-compression columns.',
 '        Compression and output stages are preserved unchanged.', '        """',
 '        columns = self._product_columns_before_compensation(a, b, c, d, zero, one)',
 '        del columns[4][1]', '        columns[4].append(one)']
 for i,(_,expression) in enumerate(action_src):lines.append(f'        compensation_{i} = {expression}')
 for k in sorted(groups):
  for j in sorted(groups[k],reverse=True):lines.append(f'        del columns[{k}][{j}]')
 for i,(k,_) in enumerate(action_src):lines.append(f'        columns[{k}].append(compensation_{i})')
 lines.extend(['        return columns','',''])
 return PREFIX+'\n'.join(lines)+SUFFIX

# Proxy estimates deletion error jointly, rounded at actual Q4.7 boundaries.
# Constant and observation-based compensation are optimized via deterministic
# coordinate descent over weighted actions, with a small greedy stump search.
def score(deleted,actions):
 delta=np.zeros(len(small),dtype=np.int64)
 for key in deleted:delta+=idx[key][3]
 for k,kind,arg in actions:
  if kind=='one':delta-=1<<k
  elif kind=='input':delta-=(1<<k)*v[p.input_ids[arg[0]*9+arg[1]]]
  else:delta-=(1<<k)*v[cols[arg[0]][arg[1]]]
 return approx_error(delta)

def fit(deleted):
 action=[];cur=score(deleted,action)
 # Weighted signed target and output rounding boundary govern selection.
 options=[(k,'one',None) for k in range(6,11)]
 options += [(k,'input',(bus,bit)) for k in range(6,11) for bus in range(4) for bit in range(0,5)]
 options += [(k,'slot',(s[0],s[1])) for k in range(6,11) for s in slots if s[0]<=8 and (s[0],s[1]) not in deleted and s[4]>.15]
 # Exact score on small subset; add fanin and slot penalties in proxy.
 for it in range(3):
  if remaining()<90:break
  best=None;best_val=cur
  for candidate in options:
   if candidate in action:continue
   trial=action+[candidate]
   value=score(deleted,trial)+2e-5*len(trial)+(1e-5 if candidate[1]!='one' else 0)
   if value<best_val:best_val=value;best=candidate
  if best is None:break
  action.append(best);cur=score(deleted,action)
 return action,cur

# Seeded greedy, beam, backward removal and random restart produce diverse sizes.
ranking=sorted(slots,key=lambda s:(s[0],-s[4],s[1]))
sets=[]
def register(keys):
 keys=tuple(sorted(set(keys)))
 if keys and len(keys)<=24 and keys not in seen:seen.add(keys);sets.append(keys)
seen=set()
for width in (1,2,3,4,6,8,12,16,20,24):
 for ordering in (ranking, sorted(slots,key=lambda s:(s[0],s[4],s[1])),sorted(slots,key=lambda s:(-s[5],s[0],s[1]))):
  register([(s[0],s[1]) for s in ordering[:width]])
 for lo in range(4,9):
  group=[s for s in slots if lo<=s[0]<=min(10,lo+2)]
  register([(s[0],s[1]) for s in group[:width]])
 for repeat in range(3):
  shuffled=slots.copy();RNG.shuffle(shuffled)
  register([(s[0],s[1]) for s in shuffled[:width]])
# Proxy beam expands and prunes across independently selected weighted columns.
beam=[()]
for depth in range(1,13):
 if remaining()<90:break
 candidates=[]
 for parent in beam:
  for s in ranking[:min(34,len(ranking))]:
   keys=tuple(sorted(set(parent+((s[0],s[1]),))))
   if len(keys)!=depth:continue
   delta=sum((idx[key][3] for key in keys),np.zeros(len(small),dtype=np.int64))
   candidates.append((approx_error(delta)-0.00012*len(keys),keys))
 beam=[keys for _,keys in sorted(candidates,key=lambda x:x[0])[:5]]
 for keys in beam:register(keys)
# Backward deletion and seeded hill-climbing for diverse large sets.
for _ in range(20):
 if remaining()<90:break
 keys=set(RNG.choice(sets))
 for iteration in range(15):
  if remaining()<90:break
  proposals=[]
  for j in range(8):
   new=set(keys)
   if new and RNG.random()<.5:new.remove(RNG.choice(sorted(new)))
   if len(new)<24:new.add((lambda s:(s[0],s[1]))(RNG.choice(slots)))
   if not new:continue
   delta=sum((idx[key][3] for key in new),np.zeros(len(small),dtype=np.int64))
   proposals.append((approx_error(delta)-.00004*len(new),new))
  if proposals:keys=min(proposals,key=lambda x:x[0])[1]
 register(keys)
# Rank before expensive standalone circuit evaluations. Keep progressive sizes.
ranked=[]
for keys in sets:
 if remaining()<90:break
 delta=sum((idx[key][3] for key in keys),np.zeros(len(small),dtype=np.int64))
 predicted=approx_error(delta)
 ranked.append((predicted-.00018*len(keys),keys,predicted))
ranked.sort(key=lambda x:x[0])
selected=[]
for width in (1,2,3,4,6,8,12,16,20,24):
 eligible=[x for x in ranked if len(x[1])==width]
 selected+=eligible[:min(3,len(eligible))]
selected+=ranked[:40]
selected=list(dict((x[1],x) for x in selected).values())
selected.sort(key=lambda x:x[0])
LOG['proxy_sets_considered']=len(sets);LOG['proxy_selected']=len(selected);save()

def objective(metrics):return [metrics['gate_cost'],metrics['evm_db'],metrics['partial_product_count']]
def eligible(obj):return obj[1]<-57.6 and not any(all(y<=x+1e-8 for x,y in zip(obj,old)) for old in ARCHIVE)

best=None
for proxy,deleted,predicted in selected[:80]:
 if remaining()<95:break
 # Prioritize good proxy but never abandon wide widths completely.
 actions,adjusted=fit(deleted)
 if remaining()<90:break
 tid=len(LOG['trials'])
 trialdir=HERE/'trials'/f'{tid:03d}';trialdir.mkdir(parents=True,exist_ok=True)
 path=trialdir/'candidate.py';path.write_text(source(deleted,actions))
 trial={'id':tid,'deletions':[list(x) for x in deleted], 'observations':[{'column':k,'kind':kind,'source':arg} for k,kind,arg in actions], 'proxy':predicted,'adjusted_proxy':adjusted,'path':str(path),'screen_samples':len(small),'validation_samples':len(large)}
 try:
  c=load(path).build_circuit();c.validate();cost=c.gatecost().total;count=c.partial_product_count
  trial.update(gate_cost=cost,partial_product_count=count)
  # Standalone circuit evaluation on two fixed workload subsequences.
  sr=np.array(c.simulate_many(small.tolist()),dtype=np.int64)
  e=ref/128-np.floor(sr/128+0.5)
  trial['screen_evm_db']=float(20*np.log10(np.linalg.norm(e)/np.linalg.norm(ref/128)))
  if trial['screen_evm_db']<-57.40 and remaining()>75:
   lr=np.array(c.simulate_many(large.tolist()),dtype=np.int64)
   true=(large[:,0]*large[:,1]+large[:,2]*large[:,3]).astype(np.float64)/128
   err=true-np.floor(lr/128+0.5)
   trial['validation_evm_db']=float(20*np.log10(np.linalg.norm(err)/np.linalg.norm(true)))
   if trial['validation_evm_db']<-57.53 and (best is None or count<best['partial_product_count'] or cost<best['gate_cost']):
    # Full verification starts only with ample deadline remaining.
    if remaining()>110:
     env=dict(os.environ,OPEN_QUESTION_SOLVER_ROOT='/home/guoliang/open_question_solver')
     gc=subprocess.run([sys.executable,str(ROOT/'gate_cost.py'),str(path)],capture_output=True,text=True,env=env,timeout=30,check=True)
     ev=subprocess.run([sys.executable,str(ROOT/'eval.py'),str(path),'--stimulus-file',str(ROOT/'stimulus.npy')],capture_output=True,text=True,env=env,timeout=min(90,max(50,remaining()-20)),check=True)
     metrics={**json.loads(gc.stdout),**json.loads(ev.stdout)};trial['full_metrics']=metrics
     trial['eligible']=eligible(objective(metrics))
     if trial['eligible'] and (best is None or metrics['partial_product_count']<best['partial_product_count'] or (metrics['gate_cost']<best['gate_cost'] and metrics['evm_db']<=best['evm_db'])):
      best={**metrics,'path':str(path),'deletions':trial['deletions'],'observations':trial['observations'],'id':tid}
 except Exception as ex:trial['error']=repr(ex)
 LOG['trials'].append(trial);LOG['best']=best;save()
 print('trial',tid,'removed',len(deleted),'corrections',len(actions),'proxy',round(adjusted,5),'cost',trial.get('gate_cost'),'screen',round(trial.get('screen_evm_db',0),4),'validation',round(trial.get('validation_evm_db',0),4),'full',trial.get('full_metrics',{}).get('evm_db'),'time',round(remaining(),1),flush=True)
LOG['stopped_at']=time.monotonic();LOG['remaining']=remaining();LOG['best']=best;save()
print('DONE',json.dumps({'trials':len(LOG['trials']),'best':best,'remaining':remaining()}),flush=True)
