"""Local low-boundary construction variants; screen on configured stimulus."""
from pathlib import Path
import importlib.util, json, numpy as np
ROOT=Path('/home/guoliang/multiplier')
D=ROOT/'experiments/5/candidate_g0005_0000/deep_optimization'
parent=(D.parent/'parent.py').read_text()
variants={
 'booth_low_implied_negation':parent.replace('self._and(two, get_xor(k - 1)))','self._and(two, self._not(m[2]) if step == 0 and k == 3 else get_xor(k - 1)))'),
 'col3_all_standard':parent.replace('col == 3 and compressor_index <= 1:', 'col == -1 and compressor_index <= 1:'),
 'col7_or_sum':parent.replace('col <= 6 else self._xor(bucket[0], carry)', 'col <= 7 else self._xor(bucket[0], carry)'),
 'native_xor_selector':parent.replace('self._xor(generated_m, low)', 'self._gate("XOR", generated_m, low)'),
}
for lo,hi in [(4,6),(4,7),(5,7),(6,7),(4,4),(5,5),(6,6),(7,7),(8,18)]:
 for permutation in ['x1, x2, x0','x2, x0, x1','x1, x0, x2']:
  key=f'reorder_{lo}_{hi}_{permutation.replace(", ", "")}'
  variants[key]=parent.replace('total, carry = self._add3(x0, x1, x2)',f'if {lo} <= col <= {hi}:\n                        x0, x1, x2 = {permutation}\n                    total, carry = self._add3(x0, x1, x2)')
samples=np.load(ROOT/'stimulus.npy',allow_pickle=False)
subset=samples[::257].astype(np.int64)
ref=(subset[:,0]*subset[:,1]+subset[:,2]*subset[:,3]).astype(np.float64)/128
results=[]
for name,source in [('parent',parent),*variants.items()]:
 path=D/(name+'.py');path.write_text(source)
 spec=importlib.util.spec_from_file_location('trial_'+name,path)
 m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 circuit=m.build_circuit();circuit.validate()
 raw=np.asarray(circuit.simulate_many(subset.tolist()),dtype=np.float64)
 error=ref-np.floor(raw/128+0.5)
 result={'name':name,'gate_cost':circuit.gatecost().total,'partial_product_count':circuit.partial_product_count,'screen_evm_db':float(20*np.log10(np.linalg.norm(error)/np.linalg.norm(ref))),'screen_bias':float((ref-raw/128).mean()),'screen_rmse':float(np.sqrt(np.mean(error*error))),'screen_max_abs_error':float(np.abs(error).max()),'screen_cases':len(subset)}
 results.append(result);print(json.dumps(result),flush=True)
(D/'screen.json').write_text(json.dumps(results,indent=2)+'\n')
