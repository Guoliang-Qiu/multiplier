"""Measure exact output bit-six multi-output carry network variants."""
import importlib.util,sys,json
from pathlib import Path
import numpy as np
sys.path.insert(0,'/home/guoliang/open_question_solver')
root=Path('/home/guoliang/multiplier');d=root/'experiments/4/candidate_g0004_0001/deep_optimization';p=root/'experiments/4/candidate_g0004_0001/parent.py';src=p.read_text()
old='''                outputs.append(bucket[0] if len(bucket) == 1 else self._xor(bucket[0], bucket[1]))
                if len(bucket) > 1:
                    carry = self._and(bucket[0], bucket[1])'''
assert src.count(old)==1
variants={
 'round_or':'''                outputs.append(self._or(bucket[0], bucket[1]) if col == 6 and len(bucket) == 2 else bucket[0] if len(bucket) == 1 else self._xor(bucket[0], bucket[1]))
                if len(bucket) > 1:
                    carry = self._and(bucket[0], bucket[1])''',
 'round_left':'''                outputs.append(bucket[0] if col == 6 and len(bucket) == 2 else bucket[0] if len(bucket) == 1 else self._xor(bucket[0], bucket[1]))
                if len(bucket) > 1:
                    carry = self._and(bucket[0], bucket[1])''',
 'round_right':'''                outputs.append(bucket[1] if col == 6 and len(bucket) == 2 else bucket[0] if len(bucket) == 1 else self._xor(bucket[0], bucket[1]))
                if len(bucket) > 1:
                    carry = self._and(bucket[0], bucket[1])''',
 'round_and':'''                outputs.append(self._and(bucket[0], bucket[1]) if col == 6 and len(bucket) == 2 else bucket[0] if len(bucket) == 1 else self._xor(bucket[0], bucket[1]))
                if len(bucket) > 1:
                    carry = self._and(bucket[0], bucket[1])''',
 'xor_native':'''                outputs.append(bucket[0] if len(bucket) == 1 else self._gate('XOR', bucket[0], bucket[1]))
                if len(bucket) > 1:
                    carry = self._and(bucket[0], bucket[1])''',
 'ha_reference':'''                if len(bucket) == 1:
                    outputs.append(bucket[0])
                else:
                    total, carry = self._ha(bucket[0], bucket[1])
                    outputs.append(total)''',
 'xor_reuse_carry':'''                if len(bucket) == 1:
                    outputs.append(bucket[0])
                else:
                    carry = self._and(bucket[0], bucket[1])
                    outputs.append(self._and(self._or(bucket[0], bucket[1]), self._not(carry)))''',
 'xor_demorgan':'''                if len(bucket) == 1:
                    outputs.append(bucket[0])
                else:
                    carry = self._and(bucket[0], bucket[1])
                    outputs.append(self._not(self._or(carry, self._not(self._or(bucket[0], bucket[1])))))''',
}
def load(path):
 s=importlib.util.spec_from_file_location('trial',path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m.Candidate()._build_circuit()
samples=np.asarray(np.load(root/'stimulus.npy',mmap_mode='r')[::257][:4096]);orig=load(p);base=orig.simulate_many(samples.tolist());rows=[]
for name,body in variants.items():
 path=d/name/'candidate.py';path.parent.mkdir(parents=True,exist_ok=True);path.write_text(src.replace(old,body));c=load(path);c.validate();raw=c.simulate_many(samples.tolist());rows.append({'name':name,'cost':c.gatecost().total,'slots':c.partial_product_count,'raw_mismatch':sum(a!=b for a,b in zip(raw,base))})
(d/'output_trials.json').write_text(json.dumps(rows,indent=2));print(json.dumps(rows,indent=2))
