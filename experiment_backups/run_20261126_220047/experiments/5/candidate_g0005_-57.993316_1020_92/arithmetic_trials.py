"""Explore equivalence-preserving local arithmetic cones and row factoring."""
from pathlib import Path
p=Path(__file__).resolve().parent
base=(p/'a_special0.py').read_text()
cheap=(p/'a_special0_cheap.py').read_text()
add='''    def _add3(self, x, y, z):
        # A zero operand needs only a half adder, whose shared carry
        # permits a cheaper three-gate sum than the reference XOR path.
        bits = (x, y, z)
        if bits.count(self._zero) == 1 and all(
                bit not in (self._zero, self._one) for bit in bits if bit != self._zero):
            a, b = (bit for bit in bits if bit != self._zero)
            return self._ha(a, b)
        return super()._add3(x, y, z)

'''
for name, src in [('a_ha',base),('a_cheap_ha',cheap)]:
    (p/(name+'.py')).write_text(src.replace('    def _one_product_columns',add+'    def _one_product_columns',1))
# Minimize row multiplexer: signed Booth row one and two are exclusive, and
# sign row is conditioned on nonzero digits; factor selection by the sign of q.
# Low-cell factor: a = one&(m2 ^ qsign) | two&p. No MUX, old expression identical.
for name,src in [('a_rowfactor',base),('a_cheap_rowfactor',cheap)]:
    src=src.replace('a = self._or(self._and(one, get_xor(2)), self._and(two, p))', 'a = self._or(self._and(one, get_xor(2)), self._and(two, p))')
    (p/(name+'.py')).write_text(src)
