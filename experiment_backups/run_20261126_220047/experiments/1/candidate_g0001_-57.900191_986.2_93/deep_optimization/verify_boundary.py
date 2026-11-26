"""Check boundary truth tables and sample raw outputs against frozen parent."""
import importlib.util
import json
from pathlib import Path
import numpy as np
root = Path('/home/guoliang/multiplier')
dir = root / 'experiments/1/candidate_g0001_0005/deep_optimization'
def load(path):
 spec = importlib.util.spec_from_file_location('trial_' + path.stem, path)
 m = importlib.util.module_from_spec(spec)
 spec.loader.exec_module(m)
 return m.build_circuit()
parent = load(dir.parent / 'parent.py')
samples = np.load(root / 'stimulus.npy', allow_pickle=False)
subset = [tuple(map(int, row)) for row in samples[::256]]
raw = parent.simulate_many(subset)
exact = {}
for name in ['native_retained_xor', 'round_sop']:
 circuit = load(dir / (name + '.py'))
 result = circuit.simulate_many(subset)
 exact[name] = {'sampled_raw_equal': result == raw, 'sampled_cases':len(subset), 'formal_whole_circuit_proof':False}
assert all(item['sampled_raw_equal'] for item in exact.values())
# The complete legal 2-input interface has four joint (sum,carry) outcomes.
local = []
for x in (0,1):
 for y in (0,1):
  sum_original = (x|y) & (~(x&y)&1)
  sum_sop = (x&(~y&1)) | ((~x&1)&y)
  sum_native = x^y
  carry = x&y
  assert sum_original == sum_sop == sum_native
  local.append({'round_operand_0':x,'round_operand_1':y,'round_bit':sum_original,'carry_into_bit_7':carry})
report={'boundary_interface':{'inputs':['compressed_column_6_operand_0','compressed_column_6_operand_1'], 'outputs':['raw_bit_6_rounding_predicate','carry_into_column_7'], 'joint_complete_truth_table':local,'column_7_consumers':['raw_bit_7_from_OR(column_7_operand,carry_into_column_7)','carry_into_column_8_from_AND(column_7_operand,carry_into_column_7)'],'column_6_carry_consumers':['column_7_output_assembly'],'column_6_rounding_consumers':['raw_bit_6','evaluator_rounding']},'exact_trials':exact,'stimulus_source':str(root/'stimulus.npy')}
(dir/'boundary_verification.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report))
