"""Small local exact/approximate output-boundary experiments; no global graph passes."""
from pathlib import Path
root = Path('/home/guoliang/multiplier/experiments/1/candidate_g0001_0003/deep_optimization')
parent = (root.parent / 'parent.py').read_text()
old = '''                if col <= 6:
                    outputs.append(self._or(bucket[0], carry))
                    carry = self._and(bucket[0], carry)
                else:
                    total, carry = self._ha(bucket[0], carry)
                    outputs.append(total)'''
assert parent.count(old)==1
# Exact variants: special rounding sum and carry over the joint col4..7 output boundary.
variants = {
 'exact_low4_xor': old.replace('if col <= 6:', 'if col == 4:').replace('else:\n                    total, carry', 'else:\n                    total, carry'),
 'approx_low5_or': old.replace('if col <= 6:', 'if col <= 5:'),
 'approx_low4_or': old.replace('if col <= 6:', 'if col <= 4:'),
 'exact_low6_ha': old.replace('if col <= 6:', 'if col <= 5:'),
}
# More meaningful exact local alternative: col4/5 carry is AND, bit6 single row carry remains AND,
# but sum6 is XOR rather than OR, which influences Q4.7 rounding and is an approximate trial.
variants['approx_round6_xor'] = old.replace('if col <= 6:', 'if col <= 5:')
for name, replacement in variants.items():
 target = root / name / 'candidate.py'
 target.parent.mkdir(parents=True,exist_ok=True)
 target.write_text(parent.replace(old,replacement))
 print(name,target)
