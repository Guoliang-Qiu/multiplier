"""Generate local construction-stage alternatives, never rewrite built graphs."""
from pathlib import Path
p = Path(__file__).parent
s = (p/'a_primitive.py').read_text()

def put(name, changes):
    t = s
    for before, after in changes:
        assert t.count(before) == 1, (name, before, t.count(before))
        t = t.replace(before, after)
    (p/name).write_text(t)

# B's native row-cell construction (no row MUX/XOR factoring) fused with A's
# strengthened partial-product layout, compressor and output architecture.
put('fused_b_rows.py', [('if step in (1, 2) and 3 <= k <= 8 and k < q_bits_of_step - 1:', 'if False and step in (1, 2) and 3 <= k <= 8 and k < q_bits_of_step - 1:')])
# B's native Boolean primitive XOR for row selectors throughout, versus A's
# three primitive gate sharing structure.
put('native_xor.py', [('    def _xor(self, a, b):\n        # Preserve the exact XOR identity while exposing the shared absorption\n        # context to tap2\'s gate cache.  The same boundary XOR is consumed by\n        # Booth selectors and compressors, so this avoids a duplicated cone.\n        both = self._and(a, b)\n        either = self._or(a, b)\n        return self._and_absorb(either, self._not(both))\n\n', '')])
put('no_and_pattern.py', [('    def _and(self, a, b):\n', '    def _and(self, a, b):\n        return super()._and(a, b)\n\n    def _unused_and_pattern(self, a, b):\n')])
put('no_absorption.py', [('_USE_ABSORPTION = True', '_USE_ABSORPTION = False')])
put('no_factor.py', [('if getattr(self, \'_product_factor_active\', False) and kind in (\'OR\', \'AND\') and len(inputs) == 2:', 'if False and getattr(self, \'_product_factor_active\', False) and kind in (\'OR\', \'AND\') and len(inputs) == 2:')])
# Different selectors are semantically equivalent; preserve each as local
# construction-time optimizations and compare complete-circuit weighted cost.
put('row_factor_neg.py', [('cell_neg = self._and(negative, self._not(self._and(generated_m, low)))', 'cell_neg = self._and(negative, self._or(self._not(generated_m), self._not(low)))')])
# Use B-style ripple carry output at bit six, retaining all other A stages.
put('b_output6.py', [('self._or(bucket[0], carry) if col < 7 else self._xor(bucket[0], carry)', 'self._or(bucket[0], carry) if col <= 6 else self._xor(bucket[0], carry)')])
# Remove A's two discarded-sum special cases and let tap2 reference add3
# construct the exact compressor. Useful cost/accuracy comparator.
put('exact_low_compress.py', [('elif col in (4, 5) and len(all_columns[col]) == 0:', 'elif False and col in (4, 5) and len(all_columns[col]) == 0:')])
# Substitute an alternative majority factorization at A's low-column carry.
put('factor_lowcarry.py', [('carry = self._or(self._and(x0, x1), self._and(x2, self._or(x0, x1)))', 'carry = self._and(self._or(x0, x2), self._or(x1, self._and(x0, x2)))')])
print('generated variants')
