"""Produce further local optimizations of fused parent architecture."""
from pathlib import Path
folder=Path('/home/guoliang/multiplier/experiments/4/candidate_g0004_0010')
s=(folder/'fused_shared.py').read_text()
# Alternative local carry implementation for low half: majority = xy | z(x|y).
old='''                    x0x2 = self._and(x0, x2)
                    x1_or_x0x2 = self._or(x1, x0x2)
                    x0_or_x2 = self._or(x0, x2)
                    carry = self._and(x1_or_x0x2, x0_or_x2)'''
new='''                    x0x2 = self._and(x0, x2)
                    x0_or_x2 = self._or(x0, x2)
                    carry = self._or(x0x2, self._and(x1, x0_or_x2))'''
assert old in s
(folder/'fused_maj.py').write_text(s.replace(old,new))
# Replace sign recode with direct 2-to-1 select of the original pos/neg signals.
start=s.index('        for m, q in ((a, b), (c, d)):')
end=s.index('        # Compatible B-parent correction:',start)
(folder/'fused_sign.py').write_text(s[:start]+s[end:])
# Carry output conditional on partial-product truncation is retained, but use
# native XOR only in final adder rather than a locally factored XOR.
start=s.index('    def _build_outputs(self):')
end=s.index('    def xor_operands(',start)
output=s[start:end].replace('self._xor(', 'self._gate("XOR", ')
(folder/'fused_outputxor.py').write_text(s[:start]+output+s[end:])
# Drop selected high-cost G approximation when it offers no cost improvement.
start=s.index('        # Compatible B-parent correction:')
end=s.index('        return cols',start)
(folder/'a_no_g.py').write_text(s[:start]+s[end:])
# Replace Booth XOR source with native XOR to allow better sharing in _fa.
start=s.index('    def _xor(self, a, b):')
end=s.index('    def _one_product_columns',start)
(folder/'fused_nativexor.py').write_text(s[:start]+s[end:])
