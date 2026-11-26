"""Stimulus-only bitwise comparison (not a formal equivalence proof)."""
from pathlib import Path
import importlib.util
import numpy as np
from tools.circuit_kit.circuit.multiplier.tap2_9bit_multiplier import Circuit
root = Path(__file__).resolve().parents[3]
paths = [root/'generations/12/candidate_g0012_-58.026732_969_93.py', Path(__file__).resolve().parent/'trial_no_mux.py']
def load(path):
    spec = importlib.util.spec_from_file_location('candidate'+str(len(str(path))), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build_circuit()
samples = np.load(root/'stimulus.npy', allow_pickle=False)
operands = [tuple(map(int, row)) for row in samples]
a, b = [load(p) for p in paths]
ra = a.simulate_many(operands)
rb = b.simulate_many(operands)
print('sample_cases', len(ra), 'raw_output_mismatches', sum(x != y for x, y in zip(ra,rb)), 'weighted_costs', a.gatecost().total, b.gatecost().total)
