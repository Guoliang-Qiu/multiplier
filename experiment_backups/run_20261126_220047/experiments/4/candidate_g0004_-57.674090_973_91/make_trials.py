"""Generate local compliant circuit trials from read-only parent templates."""
from pathlib import Path
root = Path('/home/guoliang/multiplier')
folder = root / 'experiments/4/candidate_g0004_0010'
a = (root/'generations/4/candidate_g0004_-57.852454_973.2_92.py').read_text()
b = (root/'generations/4/candidate_g0004_-57.900191_986.2_92.py').read_text()
# Only local construction-time realization: replace MUX_XOR by its exact primitive equation.
a = a.replace('self._gate("MUX_XOR", generated_one, self._bit(m, k, zero), two, self._bit(m, k - 1, zero), cell_neg)', 'self._xor(cell_neg, self._or(self._and(generated_one, self._bit(m, k, zero)), self._and(two, self._bit(m, k - 1, zero))))')
b = b.replace('self._gate("MUX_XOR", one, self._bit(m_bits, k, zero), two, self._bit(m_bits, k - 1, zero), cell_neg)', 'self._xor(cell_neg, self._or(self._and(one, self._bit(m_bits, k, zero)), self._and(two, self._bit(m_bits, k - 1, zero))))')
a = a.replace('# Shared kit port order: (a, b, c, d, e).', '# Exact primitive-only construction of the original local cell.')
b = b.replace('# Shared kit port order: (a, b, c, d, e).', '# Exact primitive-only construction of the original local cell.')
(folder/'a_primitive.py').write_text(a)
(folder/'b_primitive.py').write_text(b)
start = a.index('        # SMT-selected G for AB column 4:')
end = a.index('        return cols', start)
g = '''        # Compatible B-parent correction: retain the CD row output and shift
        # the AB row output to column 5, omitting two lower-importance slots.
        g_0, g_2 = cols[4][0], cols[4][3]
        del cols[4][3]
        del cols[4][2]
        del cols[4][0]
        cols[4].append(g_2)
        cols[5].append(g_0)
'''
fused = a[:start] + g + a[end:]
(folder/'fused_primitive.py').write_text(fused)
# Use existing Booth XOR terms to avoid a second, independent XOR subcone.
shared = a.replace('self._xor(cell_neg, self._or(self._and(generated_one, self._bit(m, k, zero)), self._and(two, self._bit(m, k - 1, zero))))', 'self._or(self._and(generated_one, get_xor(k)), self._and(two, get_xor(k - 1)))')
(folder/'a_shared.py').write_text(shared)
(folder/'fused_shared.py').write_text(fused.replace('self._xor(cell_neg, self._or(self._and(generated_one, self._bit(m, k, zero)), self._and(two, self._bit(m, k - 1, zero))))', 'self._or(self._and(generated_one, get_xor(k)), self._and(two, get_xor(k - 1)))'))
