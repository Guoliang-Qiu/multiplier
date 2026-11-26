"""Generate local-construction trial variants; never modify delivery candidates."""
from pathlib import Path
base=Path('/home/guoliang/multiplier')
source=(base/'generations/10/candidate_g0010_-57.852454_973.2_92.py').read_text()
trial=base/'experiments/10/candidate_g0010_0010'
old='val = self._gate("MUX_XOR", generated_one, self._bit(m, k, zero), two, self._bit(m, k - 1, zero), cell_neg)'
new='val = self._xor(self._or(self._and(generated_one, self._bit(m, k, zero)), self._and(two, self._bit(m, k - 1, zero))), cell_neg)'
assert source.count(old)==1
source=source.replace(old,new)
source=source.replace('Only tap2 is required; no candidate or experiment imports.', 'Only tap2 is required; all cells use AND, OR, XOR and NOT.\nThe local Booth-row MUX expression is decomposed at creation, with no graph rewrite.')
(trial/'trial_fused.py').write_text(source)
# Exact local simplification of the correction term (high & (one | two))
# valid for Booth digit high/mid/low; preserve the rest of the architecture.
simplified=source.replace('cell_neg = self._and(negative, self._or(generated_one, two))', 'cell_neg = self._and(negative, self._not(self._and(generated_m, low)))')
assert simplified != source
(trial/'trial_simplified.py').write_text(simplified)
# Try dedicated XOR gate rather than the equivalent 3-gate Boolean cone.
direct=simplified.replace('''        both = self._and(a, b)
        either = self._or(a, b)
        return self._and(either, self._not(both))''','''        return self._gate("XOR", a, b)''')
(trial/'trial_directxor.py').write_text(direct)
# Optimized 3:2 carry uses one shared OR term with the (OR,AND)-based sum.
# Candidate's current comparator handling is left unchanged.
