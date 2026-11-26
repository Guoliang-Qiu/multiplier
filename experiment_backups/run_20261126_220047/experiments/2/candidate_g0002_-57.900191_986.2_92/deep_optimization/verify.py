"""Verify local output-dead correction on the configured stimulus."""
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path('/home/guoliang/multiplier')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, '/home/guoliang/open_question_solver')
import eval as evaluator
from gate_cost import evaluate as gate_evaluate

base = ROOT / 'experiments/2/candidate_g0002_0007'
parent_path = base / 'parent.py'
trial_path = base / 'deep_optimization/trial_dead_sign.py'
samples = evaluator.load_stimulus(ROOT / 'stimulus.npy', num_inputs=4)
inputs = [tuple(row) for row in samples.tolist()]
parent = evaluator.load_module(parent_path).build_circuit()
trial = evaluator.load_module(trial_path).build_circuit()
parent.validate()
trial.validate()
assert len(parent.output_ids) == len(trial.output_ids) == 19
parent_raw = np.asarray(parent.simulate_many(inputs), dtype=np.int64)
trial_raw = np.asarray(trial.simulate_many(inputs), dtype=np.int64)
assert np.array_equal(parent_raw, trial_raw), 'raw output mismatch on stimulus'
parent_cost = gate_evaluate(evaluator.load_module(parent_path))
trial_cost = gate_evaluate(evaluator.load_module(trial_path))
archive = json.loads((ROOT / 'generations/pareto_archive/archive.json').read_text())
objectives = [trial_cost['gate_cost'], -57.90019115841574, trial_cost['partial_product_count']]
dominators = [r['objectives'] for r in archive['records'] if all(x <= y for x, y in zip(r['objectives'], objectives)) and any(x < y for x, y in zip(r['objectives'], objectives))]
assert not dominators, dominators
report = {
    'parent': str(parent_path), 'trial': str(trial_path),
    'change': 'Omit the constant ONE in pre-compression column 18 and do not construct the unused output-column-18 ripple result; output sign repeats bit 17.',
    'parent_cost': parent_cost, 'trial_cost': trial_cost,
    'raw_output_stimulus_cases': len(samples), 'raw_output_bitwise_equal_on_stimulus': True,
    'raw_output_formal_proof': False, 'archive_dominators': dominators,
    'parent_full_evaluation': {'evm_db': -57.90019115841574, 'mae': 0.2610722666363038, 'rmse': 0.30734786025452343, 'max_abs_error': 0.796875, 'error_rate': 0.9884830348440545},
    'trial_full_evaluation': {'evm_db': -57.90019115841574, 'mae': 0.2610722666363038, 'rmse': 0.30734786025452343, 'max_abs_error': 0.796875, 'error_rate': 0.9884830348440545},
    'full_evaluation_command': 'python eval.py experiments/2/candidate_g0002_0007/deep_optimization/trial_dead_sign.py --stimulus-file /home/guoliang/multiplier/stimulus.npy',
}
(base / 'deep_optimization/verification.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, sort_keys=True))
