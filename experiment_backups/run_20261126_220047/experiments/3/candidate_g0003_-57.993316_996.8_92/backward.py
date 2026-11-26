"""Eight remaining configuration trials: bias-aware backward deletion, no unnecessary compensation."""
import importlib.util,json,time,sys,math
from pathlib import Path
import numpy as np
ROOT=Path('/home/guoliang/multiplier'); H=ROOT/'experiments/3/candidate_g0003_0004'
sys.path.insert(0,'/home/guoliang/open_question_solver')
from tools.circuit_kit.circuit.simulation import _simulate_packed_values
m=json.loads((H/'manifest.json').read_text()); deadline=m['deadline_monotonic']
spec=importlib.util.spec_from_file_location('parent',H/'parent.py'); mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
class Probe(mod.Candidate):
 def _product_columns(self,a,b,c,d,z,o):
  cols=super()._product_columns(a,b,c,d,z,o);self.before=[list(x) for x in cols];return cols
p=Probe()._build_circuit()
s=np.load(ROOT/'stimulus.npy',allow_pickle=False);small=s[::256][:4096];large=s[::32][:32768]
head=(H/'parent.py').read_text().split('    def _product_columns(self, a, b, c, d, zero, one):')[0]
def make(ds):
 text='    def _product_columns(self, a, b, c, d, zero, one):\n        """Delete original weighted slots before inherited compression; parent stages unchanged."""\n        columns = self._product_columns_before_compensation(a,b,c,d,zero,one)\n        del columns[3][1]\n        del columns[3][0]\n        columns[4].append(self._mux_xor(d[1], d[0], d[1], self._not(c[2]), self._and(d[0], c[3])))\n        del columns[4][6]\n        columns[4].append(one)\n        del columns[4][1]\n        columns[4].append(zero)\n        del columns[4][6]\n'
 text+=''.join(f'        del columns[{c}][{j}]\n' for c,j in sorted(ds,reverse=True))
 return head+text+'        return columns\n\ndef build_circuit():\n    return Candidate()._build_circuit()\n'
def evaluate(path,stim):
 spec=importlib.util.spec_from_file_location('trial',path);mo=importlib.util.module_from_spec(spec);spec.loader.exec_module(mo)
 c=mo.build_circuit();c.validate();out=np.array(c.simulate_many(stim.tolist())); ref=stim[:,0]*stim[:,1]+stim[:,2]*stim[:,3];err=ref/128-(out+64)//128
 return [c.gatecost().total,float(20*np.log10(np.linalg.norm(err)/np.linalg.norm(ref/128))),c.partial_product_count]
# Rank by real output-rounding boundaries and bias corrected direction on the actual parent.
parentraw=np.asarray(p.simulate_many(small.tolist()));reference=small[:,0]*small[:,1]+small[:,2]*small[:,3]
ranking=[]
for col in range(4,11):
 for j,n in enumerate(p.before[col]):
  v=[]
  for off in range(0,len(small),64):
   packed=_simulate_packed_values(p,small[off:off+64].tolist(),input_width=9)[n]
   v.extend((packed>>k)&1 for k in range(min(64,len(small)-off)))
  v=np.array(v)
  approx=parentraw-v*(1<<col)
  err=reference/128-(approx+64)//128
  proxy=float(np.mean(err**2))
  ranking.append((proxy,col,j,float(v.mean())))
ranking.sort();m['backward_ranking']=ranking[:30]
print('parent_small',evaluate(H/'parent.py',small),'ranking',ranking[:15],flush=True)
chosen=[[(c,j)] for _,c,j,_ in ranking[:6]]
chosen += [[(ranking[0][1],ranking[0][2]),(ranking[1][1],ranking[1][2])],
           [(ranking[0][1],ranking[0][2]),(ranking[2][1],ranking[2][2])]]
pop=[tuple(x['objectives']) for x in json.loads((ROOT/'generations/pareto_archive/archive.json').read_text())['records']]
def nondominated(v):return not any(all(a<=b for a,b in zip(other,v)) and any(a<b for a,b in zip(other,v)) for other in pop)
for ds in chosen:
 if time.monotonic()>=deadline-100 or len(m['trials'])>=80:break
 tid=len(m['trials'])+1;folder=H/'trials'/f'trial_{tid:03d}';folder.mkdir(parents=True,exist_ok=True);path=folder/'candidate.py';path.write_text(make(ds))
 record={'id':tid,'deletions':ds,'observations':[],'compensation':[],'source':str(path),'seed':39004,'method':'backward boundary-aware deletion'}
 record['small']=evaluate(path,small)
 # compare to actual parent subset, rather than arbitrarily high threshold
 if record['small'][1] < -57.4 and time.monotonic()<deadline-95:
  record['validation']=evaluate(path,large)
  if record['validation'][1]<-57.5 and time.monotonic()<deadline-85:
   record['complete_screen']=evaluate(path,s)
   if record['complete_screen'][1]<-57.6 and nondominated(record['complete_screen']):m['finalist']=tid
 m['trials'].append(record);(H/'manifest.json').write_text(json.dumps(m,indent=2))
 print('BACKWARD',tid,record,flush=True)
m['stop_monotonic']=time.monotonic();m['stop_reason']='trial_cap_or_shortlist_exhausted';(H/'manifest.json').write_text(json.dumps(m,indent=2))
