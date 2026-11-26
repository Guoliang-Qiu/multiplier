"""Compare frozen raw buses for parent and construction-time local trials."""
import sys
from pathlib import Path
import numpy as np
ROOT = Path('/home/guoliang/multiplier')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, '/home/guoliang/open_question_solver')
import eval as evaluator
samples = evaluator.load_stimulus(ROOT / 'stimulus.npy', num_inputs=4)
for name, source in [('parent', ROOT / 'experiments/3/candidate_g0003_0007/parent.py'), ('handoff', ROOT / 'generations/3/candidate_g0003_0007.py')]:
    raw = np.asarray(evaluator.load_module(source).build_circuit().simulate_many(samples.tolist()), dtype=np.int32)
    np.save(Path(__file__).parent / (name + '_raw.npy'), raw)
    print(name, raw.shape, int(raw.sum()), flush=True)
