"""Finite local arithmetic-cone construction trials; external stimulus only."""
import importlib.util,json,sys
from pathlib import Path
import numpy as np
root=Path('/home/guoliang/multiplier');base=root/'experiments/4/candidate_g0004_0002/deep_optimization'
source=(root/'experiments/4/candidate_g0004_0002/parent.py').read_text()
sys.path.insert(0,'/home/guoliang/open_question_solver')
stim=np.load(root/'stimulus.npy',mmap_mode='r')[::137].tolist()
def build(path):
    sp=importlib.util.spec_from_file_location('local_trial',path); mod=importlib.util.module_from_spec(sp);sp.loader.exec_module(mod);c=mod.build_circuit();c.validate();return c
parent=build(root/'experiments/4/candidate_g0004_0002/parent.py');raw=parent.simulate_many(stim)
results=[]
for name,old,new in [
 ('ha_round','outputs.append(bucket[0] if len(bucket) == 1 else self._xor(bucket[0], bucket[1]))\n                if len(bucket) > 1:\n                    carry = self._and(bucket[0], bucket[1])','if len(bucket) == 1:\n                    outputs.append(bucket[0])\n                else:\n                    round_bit, carry = self._ha(bucket[0], bucket[1])\n                    outputs.append(round_bit)'),
 ('fa_carry_swap','total, carry = self._add3(x0, x1, x2)','total, carry = self._add3(x2, x1, x0)'),
 ('fa_carry_rotate','total, carry = self._add3(x0, x1, x2)','total, carry = self._add3(x1, x2, x0)'),
 ('fa_output_swap','total, carry = self._add3(bucket[0], bucket[1], carry)','total, carry = self._add3(carry, bucket[1], bucket[0])'),
 ('fa_output_rotate','total, carry = self._add3(bucket[0], bucket[1], carry)','total, carry = self._add3(bucket[1], carry, bucket[0])'),
 ('or7_disjoint','outputs.append(self._or(bucket[0], carry) if col < 7 else self._xor(bucket[0], carry))','outputs.append(self._or(bucket[0], carry) if col < 8 else self._xor(bucket[0], carry))'),
 ]:
    assert source.count(old)==1,(name,source.count(old))
    path=base/(name+'.py');path.write_text(source.replace(old,new))
    try:
        c=build(path);r=c.simulate_many(stim);diff=sum(x!=y for x,y in zip(r,raw))
        info=dict(name=name,gate_cost=c.gatecost().total,slots=c.partial_product_count,sampled_raw_mismatch=diff,sample_size=len(stim));results.append(info);print(info,flush=True)
    except Exception as e:
        results.append(dict(name=name,error=repr(e)));print(results[-1],flush=True)
(base/'trial_screen.json').write_text(json.dumps(results,indent=2)+'\n')
