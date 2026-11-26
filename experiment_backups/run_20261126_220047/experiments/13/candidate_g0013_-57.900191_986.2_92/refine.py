"""Second-stage deterministic observation predicate and greedy compensation search."""
import json,time,random,pathlib,sys,numpy as np
sys.path.insert(0,'/home/guoliang/multiplier/experiments/13/candidate_g0013_0005')
import search as s
R=s.R;D=s.D; state=s.state;deadline=s.deadline

def main():
 m=json.loads((D/'manifest.json').read_text()); samples=np.asarray(np.load(R/'stimulus.npy',mmap_mode='r')[::257],dtype=np.int64); validation=np.asarray(np.load(R/'stimulus.npy',mmap_mode='r')[::37],dtype=np.int64)
 c=s.gate_cost.load_module(D/'parent.py').Candidate();a,b,cc,d,z,o=c.setup();cols=c._product_columns_before_compensation(a,b,cc,d,z,o)
 vals=s.signals(c,samples); baseline=s.subset(D/'parent.py',samples)['raw'];ref=(samples[:,0]*samples[:,1]+samples[:,2]*samples[:,3])/128
 pool=[]
 for col in range(4,11):
  for pos,node in enumerate(cols[col]):
   if node in (z,o) or (col,pos) in s.existing:continue
   pool.append(((col,pos),node,vals[node].astype(np.float64)*(1<<col)))
 features=[(f'{bus}[{bit}]',vals[nid].astype(np.float64)) for bus,bits in zip('abcd',(a,b,cc,d)) for bit,nid in enumerate(bits)]
 for col in range(4,11):
  for pos,node in enumerate(cols[col]):
   if node not in (z,o):features.append((f'obs_{col}_{pos}',vals[node].astype(np.float64)))
 repeat={}
 for key,node,_ in pool:repeat.setdefault(node,[]).append(key)
 groups=[(key,) for key,_,_ in pool]
 groups +=[tuple(x) for x in repeat.values() if len(x)>1]
 for col in (4,5,6,7,8):
  keys=[k for k,_,_ in pool if k[0]==col]
  for i in range(len(keys)):
   for j in range(i+1,len(keys)):groups.append((keys[i],keys[j]))
 # Proxy variance / weighted error combined with actual rounding-boundary crossings.
 lookup={key:contrib for key,_,contrib in pool};rng=random.Random(state['seed']+2)
 ranked=[]
 for group in groups:
  delta=sum((lookup[key] for key in group),np.zeros(len(samples)))
  e=ref-np.floor((baseline-delta)/128+0.5)
  ranked.append((float(np.mean(e*e)-0.000014*len(group)-0.00000004*np.var(delta)),group))
 ranked.sort(key=lambda p:p[0]);groups=[g for _,g in ranked[:80]]
 # Reserve some diverse high-column patterns to avoid overfitting to small slots.
 groups+= [g for _,g in sorted((x for x in ranked if max(key[0] for key in x[1])>=8),key=lambda x:x[0])[:15]]
 population=[]
 for f in sorted((R/'generations').glob('*/summary.json')):
  try:population.extend(tuple(x['objectives']) for x in json.loads(f.read_text()).get('population',[]) if x.get('passed'))
  except (ValueError,KeyError):pass
 population.extend(tuple(x['objectives']) for x in json.loads((R/'generations/pareto_archive/archive.json').read_text())['records'])
 dominated=lambda a:any(all(x<=y+1e-8 for x,y in zip(p,(a['gate_cost'],a['evm_db'],a['partial_product_count']))) and any(x<y-1e-8 for x,y in zip(p,(a['gate_cost'],a['evm_db'],a['partial_product_count']))) for p in population)
 seen=set();survivors=[]
 for group in groups:
  if time.monotonic()>deadline-100 or len(m['trials'])>=80:break
  group=tuple(sorted(group))
  if group in seen:continue
  seen.add(group);delta=sum((lookup[key] for key in group),np.zeros(len(samples)))
  # Optimize nearest weighted action with seeded greedy coordinate descent over
  # predicate, weight and repeated/nonconsecutive compensation columns.
  correction=np.zeros(len(samples));actions=[];current=float(np.mean((ref-np.floor((baseline-delta)/128+0.5))**2))
  choices=[]
  for weight in range(4,11):
   for name,array in features:
    if name.startswith('obs_') and tuple(map(int,name[4:].split('_'))) in group:continue
    choices.append((weight,name,array))
  for step in range(2):
   if time.monotonic()>deadline-100:break
   best=None
   for weight,name,array in choices:
    new=correction+(1<<weight)*array
    loss=float(np.mean((ref-np.floor((baseline-delta+new)/128+0.5))**2))
    score=loss+0.000024*(step+1)+0.000008*(name.startswith('obs_'))
    if best is None or score<best[0]:best=(score,weight,name,array,loss)
   if best is None or best[0]>=current-0.000002:break
   _,weight,name,array,current=best;actions.append((weight,name));correction+=(1<<weight)*array
  if not actions:continue
  i=len(m['trials'])+1;folder=D/f'trial_{i:03d}';folder.mkdir(exist_ok=True);path=folder/'candidate.py'
  text=s.parent[:s.begin]+'    def _product_columns(self, a, b, c, d, zero, one):\n        """Delete original slots; insert locally predicted observation bits before compression."""\n        columns = self._product_columns_before_compensation(a, b, c, d, zero, one)\n        g_0, g_2 = columns[4][0], columns[4][3]\n'
  for name in sorted(set(name for _,name in actions if name.startswith('obs_'))):
   col,pos=map(int,name[4:].split('_'));text+=f'        {name} = columns[{col}][{pos}]\n'
  for col,pos in sorted(s.existing|set(group),reverse=True):text+=f'        del columns[{col}][{pos}]\n'
  text+='        columns[4].append(g_2)\n        columns[5].append(g_0)\n'
  for weight,name in actions:text+=f'        columns[{weight}].append({name})\n'
  path.write_text(text+'        return columns\n'+s.parent[s.end:])
  result=s.subset(path,samples);result.pop('raw');record={'trial':i,'deletions':group,'observations':[name for _,name in actions],'compensation':actions,'seed':state['seed']+2,'proxy':current,'small':result,'source':str(path)}
  if result['evm_db']<-57.49 and not dominated(result):
   check=s.subset(path,validation);check.pop('raw');record['medium']=check
   if check['evm_db']<-57.58 and not dominated(check):survivors.append(record)
  m['trials'].append(record);(D/'manifest.json').write_text(json.dumps(m,indent=2)+'\n');print('trial',i,group,actions,result,'remaining',int(deadline-time.monotonic()),flush=True)
 print('survivors',len(survivors),flush=True)
 survivors.sort(key=lambda x:x['medium']['gate_cost']+x['medium']['partial_product_count']*5+max(0,x['medium']['evm_db']+57.8)*100)
 for record in survivors[:5]:
  if time.monotonic()>deadline-55:break
  module=s.gate_cost.load_module(pathlib.Path(record['source'])); cost=s.gate_cost.evaluate(module);performance=s.ev.evaluate(module,R/'stimulus.npy');record['full']={**cost,'evm_db':performance['evm_db'],'performance':performance}
  if performance['evm_db']<-57.6 and not dominated(record['full']):
   winner=m['winner'];rank=lambda x:x['full']['gate_cost']+5*x['full']['partial_product_count']+100*max(0,x['full']['evm_db']+57.8)
   if winner is None or rank(record)<rank(winner):m['winner']=record
  (D/'manifest.json').write_text(json.dumps(m,indent=2)+'\n');print('FULL',record['trial'],record['full']['gate_cost'],performance['evm_db'],flush=True)
 m['search_end']=time.monotonic();(D/'manifest.json').write_text(json.dumps(m,indent=2)+'\n')
if __name__=='__main__':main()
