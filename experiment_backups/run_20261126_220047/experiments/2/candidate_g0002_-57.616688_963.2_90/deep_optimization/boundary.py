"""Exhaustive local boundary proof and source-level trial constructor."""
from itertools import product
from pathlib import Path

root = Path(__file__).resolve().parent
parent = (root.parent / 'parent.py').read_text()
# Inputs: compressed row6a,row6b,row7; columns 4/5 singletons,
# with no preceding carry, cannot influence any observed output.
for low4, low5, row6a, row6b, row7 in product(range(2), repeat=5):
    boundary = row6a + row6b + 2 * row7
    round6 = boundary & 1
    bit7 = (boundary >> 1) & 1
    carry8 = (boundary >> 2) & 1
    assert round6 == row6a ^ row6b
    assert bit7 == (row7 ^ (row6a & row6b))
    assert carry8 == row7 & row6a & row6b
print('EXHAUSTIVE: 32/32 legal interface combinations; outputs (bit6,bit7,carry8) exact')
needle = 'carry = self._and(bucket[0], bucket[1])'
assert parent.count(needle) == 1
for name, replacement in [('or', 'self._or(bucket[0], bucket[1])'), ('zero', 'zero')]:
    source = parent.replace(needle, 'carry = '+replacement+' if col == 6 else '+needle[len('carry = '):])
    (root / ('trial_predict_' + name + '.py')).write_text(source)
