"""Construction-time local compressor/output variants; configured stimulus only."""
from pathlib import Path
import importlib.util, json, subprocess, sys
import numpy as np
ROOT=Path('/home/guoliang/multiplier')
HERE=ROOT/'experiments/2/candidate_g0002_0006/deep_optimization'
SRC=(ROOT/'generations/2/candidate_g0002_0006.py').read_text()
STIM=ROOT/'stimulus.npy'
sys.path.insert(0,'/home/guoliang/open_question_solver')
def load(path,name):
 spec=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
samples=np.load(STIM,mmap_mode='r')
subset=np.asarray(samples[::128],dtype=np.int64)
reference=(subset[:,0]*subset[:,1]+subset[:,2]*subset[:,3])/128
base=load(ROOT/'generations/2/candidate_g0002_0006.py','deep_base').build_circuit()
base_raw=np.asarray(base.simulate_many(subset.tolist()))
variants={
 'exact_col3': ('if col == 3 and compressor_index <= 1:', 'if False:'),
 'xor_col3_sum': ('total = self._xor(b_or_ac, a_or_c)', 'total = super()._xor(b_or_ac, a_or_c)'),
 'xor_native_all': ('        both = self._and(a, b)\n        either = self._or(a, b)\n        return self._and_absorb(either, self._not(both))','        return super()._xor(a, b)'),
 'carry_majority': ('carry = self._and(x1_or_x0x2, x0_or_x2)', 'carry = self._or(x0x2, self._and(x1, x0_or_x2))'),
 'col3_carry_majority': ('carry = self._and(b_or_ac, a_or_c)', 'carry = self._or(ac, self._and(x1, a_or_c))'),
 'col3_native_sum': ('total = self._xor(b_or_ac, a_or_c)', 'total = self._and(self._or(b_or_ac, a_or_c), self._not(carry))'),
 'output_native_xor': ('self._xor(bucket[0], carry)', 'super()._xor(bucket[0], carry)'),
 'output_native_double': ('self._xor(bucket[0], bucket[1])', 'super()._xor(bucket[0], bucket[1])'),
 'top_booth_original': ('new = self._and(active, self._not(self._xor(q[7], m[k])))','new = old'),
 'top_booth_mux': ('new = self._and(active, self._not(self._xor(q[7], m[k])))','new = self._gate("MUX_XOR", pos, m[k], neg, self._not(m[k]), zero)'),
}
records=[]
for name,(old,new) in variants.items():
 assert SRC.count(old)==1,(name,SRC.count(old))
 path=HERE/(name+'.py');path.write_text(SRC.replace(old,new))
 try:
  circuit=load(path,'deep_'+name).build_circuit();circuit.validate()
  cost=circuit.gatecost().total
  raw=np.asarray(circuit.simulate_many(subset.tolist()))
  err=reference-np.floor(raw/128+.5)
  record=dict(name=name,gate_cost=cost,slots=circuit.partial_product_count,subset_mse=float(np.mean(err*err)),raw_mismatches=int(np.count_nonzero(raw!=base_raw)),max_abs_error=float(np.max(np.abs(err))))
 except Exception as exc: record=dict(name=name,error=str(exc))
 records.append(record);print(json.dumps(record),flush=True)
(HERE/'screen.json').write_text(json.dumps(records,indent=2)+'\n')
