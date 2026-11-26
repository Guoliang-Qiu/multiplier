"""Single-cone construction-time trials on frozen parent; never rewrite completed DAG."""
from pathlib import Path
base = Path('/home/guoliang/multiplier/experiments/2/candidate_g0002_0002')
root = base / 'deep_optimization'
s = (base / 'parent.py').read_text()
assert s.count('cell_neg = negative if step == 0 else self._and(negative, self._or(one, two))') == 1
variants = {
    'shared_guard': s.replace('cell_neg = negative if step == 0 else self._and(negative, self._or(one, two))',
                              'cell_neg = negative if step == 0 else d_tmp'),
    'zero_slot': s.replace('        columns[4].append(zero)\n', ''),
}
variants['combined'] = variants['shared_guard'].replace('        columns[4].append(zero)\n', '')
for name, source in variants.items():
    dest = root / name
    dest.mkdir(parents=True, exist_ok=True)
    (dest / 'candidate.py').write_text(source)
    print(dest / 'candidate.py')
