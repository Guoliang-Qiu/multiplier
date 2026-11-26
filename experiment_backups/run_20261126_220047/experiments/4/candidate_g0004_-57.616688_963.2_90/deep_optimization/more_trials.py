import json,importlib.util,sys
from pathlib import Path
sys.path.insert(0,'/home/guoliang/open_question_solver')
root=Path('/home/guoliang/multiplier');base=root/'experiments/4/candidate_g0004_0002/deep_optimization';source=(root/'experiments/4/candidate_g0004_0002/parent.py').read_text()
import numpy as np
samples=np.load(root/'stimulus.npy',mmap_mode='r')[::137].tolist()
def circ(path):
 s=importlib.util.spec_from_file_location('trial',path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);c=m.build_circuit();c.validate();return c
parent=circ(root/'experiments/4/candidate_g0004_0002/parent.py');raw=parent.simulate_many(samples)
old='outputs.append(bucket[0] if len(bucket) == 1 else self._xor(bucket[0], bucket[1]))'
old2='outputs.append(self._or(bucket[0], carry) if col < 7 else self._xor(bucket[0], carry))'
old3='total, carry = self._add3(bucket[0], bucket[1], carry)'
trials=[('native_round',old,old.replace('self._xor(bucket[0], bucket[1])','self._gate("XOR", bucket[0], bucket[1])')),
 ('native_retained',old2,old2.replace('self._xor(bucket[0], carry)','self._gate("XOR", bucket[0], carry)')),
 ('native_round_retained',old+'\n                if len(bucket) > 1:',old.replace('self._xor(bucket[0], bucket[1])','self._gate("XOR", bucket[0], bucket[1])')+'\n                if len(bucket) > 1:'),
 ('round_or',old,old.replace('self._xor(bucket[0], bucket[1])','self._or(bucket[0], bucket[1])')),
 ('carry_bit7_or',old2,old2.replace('self._xor(bucket[0], carry)','self._or(bucket[0], carry) if col == 7 else self._xor(bucket[0], carry)'))]
for name,old,new in trials:
 assert source.count(old)==1,(name,source.count(old));path=base/(name+'.py');path.write_text(source.replace(old,new));c=circ(path)
 mismatch=sum(x!=y for x,y in zip(raw,c.simulate_many(samples)))
 print(name,c.gatecost().total,c.partial_product_count,mismatch,flush=True)
