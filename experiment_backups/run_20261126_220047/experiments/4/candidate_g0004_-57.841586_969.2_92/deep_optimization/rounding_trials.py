"""Screen local bit-six rounding and bit-seven carry variants."""
import importlib.util,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,'/home/guoliang/open_question_solver')
root=Path('/home/guoliang/multiplier'); dest=root/'experiments/4/candidate_g0004_0001/deep_optimization';parent=root/'experiments/4/candidate_g0004_0001/parent.py'
source=parent.read_text()
old='''            else:
                total, carry = self._add3(bucket[0], bucket[1], carry)
                outputs.append(total)
'''
assert source.count(old)==1

def load(path):
 s=importlib.util.spec_from_file_location('variant',path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m.Candidate()._build_circuit()
samples=np.asarray(np.load(root/'stimulus.npy',mmap_mode='r')[::31][:32768]); exact=(samples[:,0]*samples[:,1]+samples[:,2]*samples[:,3])/128
base=load(parent); raw0=np.array(base.simulate_many(samples.tolist())); mse0=np.mean((exact-np.floor(raw0/128+.5))**2)
variants={'or':'self._or(bucket[0], bucket[1])','and':'self._and(bucket[0], bucket[1])','left':'bucket[0]','right':'bucket[1]','one':'one','zero':'zero','xor_cell':"self._gate('XOR', bucket[0], bucket[1])",'nor':'self._not(self._or(bucket[0],bucket[1]))'}
rows=[]
for name,expr in variants.items():
 branch=f'''            else:
                if col == 6 and carry is None:
                    x, y = bucket
                    outputs.append({expr})
                    carry = self._and(x, y)
                else:
                    total, carry = self._add3(bucket[0], bucket[1], carry)
                    outputs.append(total)
'''
 text=source.replace(old,branch)
 path=dest/name/'candidate.py';path.parent.mkdir(parents=True,exist_ok=True);path.write_text(text)
 try:
  c=load(path);c.validate();raw=np.asarray(c.simulate_many(samples.tolist())); err=exact-np.floor(raw/128+.5)
  rows.append({'name':name,'cost':c.gatecost().total,'slots':c.partial_product_count,'mse':float(np.mean(err*err)),'parent_mse':float(mse0),'raw_mismatch':int(np.sum(raw!=raw0)),'bias':float(np.mean(exact-raw/128)),'max_err':float(np.max(abs(err)))})
 except Exception as e:rows.append({'name':name,'error':str(e)})
(dest/'rounding_trials.json').write_text(json.dumps(rows,indent=2));print(json.dumps(rows,indent=2))
