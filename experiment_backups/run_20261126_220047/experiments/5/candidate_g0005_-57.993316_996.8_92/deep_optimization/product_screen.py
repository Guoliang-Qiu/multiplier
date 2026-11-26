"""Screen bounded product-cell rewrites on fixed external stimulus."""
from pathlib import Path
import importlib.util, json
import numpy as np
root=Path('/home/guoliang/multiplier'); here=root/'experiments/5/candidate_g0005_0007/deep_optimization'
source=(here.parent/'parent.py').read_text()
changes={
 'step0_two_select':('''                a = self._mux_xor(one, m_bits[2], two, p,
                                  self._and(one, q_bits[2 * step + 1]))''','''                # For first digit, two implies q[1], hence p=x_and.
                a = self._mux_xor(one, m_bits[2], two,
                                  x_and if step == 0 else p,
                                  self._and(one, q_bits[2 * step + 1]))'''),
 'top_b_xor':('''                b = self._or(self._and(one, m_bits[1]), self._and(negative, self._and(p, self._not(q))))''','''                # In the top row p&~q = m[0] XOR m[1].
                b = self._or(self._and(one, m_bits[1]), self._and(negative, self._xor(m_bits[0], m_bits[1])))'''),
}
samples=np.load(root/'stimulus.npy',mmap_mode='r')[np.linspace(0,1050623,8192,dtype=int)]
inputs=[tuple(map(int,row)) for row in samples]
def build(path,name):
 spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod.build_circuit()
base=build(here.parent/'parent.py','baseline');expected=base.simulate_many(inputs)
report={}
for name,(old,new) in changes.items():
 assert source.count(old)==1
 path=here/(name+'.py');path.write_text(source.replace(old,new))
 circuit=build(path,name);raw=circuit.simulate_many(inputs)
 report[name]={'cost':circuit.gatecost().total,'slots':circuit.partial_product_count,'raw_mismatches':sum(x!=y for x,y in zip(raw,expected))}
 print(name,report[name],flush=True)
(here/'product_screen.json').write_text(json.dumps(report,indent=2)+'\n')
