"""Probe construction-time local reductions of the fused architecture."""
from pathlib import Path
folder=Path('/home/guoliang/multiplier/experiments/4/candidate_g0004_0010')
s=(folder/'fused_shared.py').read_text()
start=s.index('    def xor_operands(')
end=s.index('def build_circuit():',start)
(folder/'fused_no_and.py').write_text(s[:start]+s[end:])
start=s.index('    def _gate(')
end=s.index('    @staticmethod',start)
(folder/'fused_no_absorb.py').write_text(s[:start]+s[end:])
# Replace zero-digit row's two-product mux with shared sign XOR for all k,
# while preserving the output row's exact bitwise meaning.
old='''                    val = self._or(self._and(generated_one, mk), self._and(negative, self._not(mk)))'''
new='''                    val = self._and(self._or(generated_one, negative), self._xor(negative, mk))'''
assert old in s
(folder/'fused_last_row.py').write_text(s.replace(old,new))
# Sum of disjoint products in the G cone: factor original SOP using a shared
# selector complement, keeping original Boolean expression exactly.
old='''                a = self._or(self._and(generated_one, get_xor(2)), self._and(two, p))'''
new='''                a = self._and(self._or(generated_one, two), self._or(self._and(generated_one, get_xor(2)), self._and(two, p)))'''
# No-op intentionally omitted from trials.
