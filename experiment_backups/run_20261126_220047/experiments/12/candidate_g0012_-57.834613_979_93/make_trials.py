"""Local architecture exploration, with all trial files confined to this directory."""
from pathlib import Path
root = Path(__file__).resolve().parent
base = (root / 'trial_base.py').read_text()
second = (root / 'trial_second.py').read_text()

def save(name, s):
    assert '_optimize_boolean_graph' not in s
    (root / (name + '.py')).write_text(s)

# In both parents XOR decompositions have equal standalone cost; an XOR cell
# may share better in low-column compressor or save the cost of unused halves.
a=base.index('    def _xor(self, a, b):')
b=base.index('    def _one_product_columns(',a)
save('trial_xor',base[:a]+base[b:])
# Original parent-1's G is an OR(selected, two), whereas parent-2 couples
# g0|~g1 in weight 4 to g0|g1 in weight 5.
a=base.index('        # SMT-selected G for AB column 4:')
b=base.index('        return cols',a)
save('trial_g',base[:a]+'''        # Transfer parent two's paired G correction to the same column layout.
        g0, g1 = cols[4][0], cols[4][1]
        del cols[4][1]
        del cols[4][0]
        cols[4].append(self._or(g0, self._not(g1)))
        cols[5].append(self._or(g0, g1))
'''+base[b:])
# Parent two's own compensation architecture with parent one's immediate
# distributive factoring and low-bit carry-only compressors.
a=base.index('    def _compress_columns(self):')
b=base.index('    def xor_operands(',a)
s=second[:second.index('    def _compress_columns(self):')]+base[a:b]+second[second.index('    def _product_columns_before_compensation_previous('):]
save('trial_second_carry',s)
# Parent one also has G simplification that can be tested without the extra
# truncated-row cell simplification (col 4 term 0).
a=base.index('        one_sel = b[0]')
b=base.index('        for m, q in ((a, b), (c, d)):',a)
save('trial_no_abcell',base[:a]+base[b:])
# Top Booth reuse: original product factorization can cost more than XOR gate
# due to exposure of the absorption graph; measure individually.
a=base.index('    def _and(self, a, b):')
b=base.index('def build_circuit():',a)
save('trial_no_and',base[:a]+base[b:])
