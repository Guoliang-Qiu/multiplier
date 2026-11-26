"""Create controlled, standalone trial variants from the inspected parent A."""
from pathlib import Path
root = Path('/home/guoliang/multiplier')
trial = root / 'experiments/5/candidate_g0005_0010'
source = (root / 'generations/5/candidate_g0005_-58.026732_970.2_93.py').read_text()
old = 'val = self._gate("MUX_XOR", generated_one, self._bit(m, k, zero), two, self._bit(m, k - 1, zero), cell_neg)'
new = 'val = self._xor(cell_neg, self._or(self._and(generated_one, self._bit(m, k, zero)), self._and(two, self._bit(m, k - 1, zero))))'
assert source.count(old) == 1
source = source.replace(old, new).replace('"""984-cost exact top-row reuse, including the k=2 boundary term.', '"""Primitive-only, construction-time-factored Booth partial products.')
source = source.replace('            # Shared kit port order: (a, b, c, d, e).', '            # The original local XOR-of-products cell is expressed in primitives.')
(trial / 'a_primitive.py').write_text(source)
# Change only the local expression of the row selector, keeping its entire truth table.
source2 = source.replace(new, 'val = self._xor(cell_neg, self._or(self._and(generated_one, self._bit(m, k, zero)), self._and(two, self._bit(m, k - 1, zero))))')
assert source2 == source
# Alternate: use tap2 native XOR for selective row cells; cost may differ due to sharing.
source3 = source.replace(new, 'val = self._gate("XOR", cell_neg, self._or(self._and(generated_one, self._bit(m, k, zero)), self._and(two, self._bit(m, k - 1, zero))))')
(trial / 'a_native_rowxor.py').write_text(source3)
# Alternate local multi-product sharing: factor common row-cell condition across k.
source4 = source.replace('cell_neg = self._and(negative, self._not(self._and(generated_m, low)))', 'cell_neg = self._and(negative, self._not(self._and(generated_m, low)))')
assert source4 == source
print('created a_primitive.py and a_native_rowxor.py')
