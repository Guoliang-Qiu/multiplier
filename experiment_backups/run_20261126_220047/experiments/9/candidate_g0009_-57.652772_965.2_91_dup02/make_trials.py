from pathlib import Path
root=Path('/home/guoliang/multiplier')
parent=(root/'generations/9/candidate_g0009_-57.652772_965.2_91.py').read_text()
folder=root/'experiments/9/candidate_g0009_0009'
old='''                    if step in (1, 2) and 3 <= k <= 8 and k < q_bits_of_step - 1:
                        # Zero digit has an all-zero row; preserve original Booth semantics.
                        cell_neg = self._and(negative, self._or(generated_one, two))
                        # Shared kit port order: (a, b, c, d, e).
                        val = self._gate("MUX_XOR", generated_one, self._bit(m, k, zero), two, self._bit(m, k - 1, zero), cell_neg)
                    else:
                        val = self._or(self._and(generated_one, get_xor(k)), self._and(two, get_xor(k - 1)))'''
assert old in parent
base=parent.replace(old,'''                    # Both Booth selectors are exclusive; the shared XOR terms
                    # directly give the primitive-only version of this local cell.
                    val = self._or(self._and(generated_one, get_xor(k)), self._and(two, get_xor(k - 1)))''')
(folder/'trial_base.py').write_text(base)
# Native XOR costs three, but may remove many supporting AND/OR nodes.
start=base.index('    def _xor(self, a, b):')
end=base.index('    def _one_product_columns(', start)
native=base[:start]+base[end:]
(folder/'trial_native.py').write_text(native)
# Constant-aware cheaper small Booth terms at step four: factor the common
# active selector and express the XNOR via an already shared native XOR.
optimized=base.replace('self._and(active, self._not(self._xor(q[7], m[k])))', 'self._and(active, self._not(self._gate("XOR", q[7], m[k])))')
(folder/'trial_xnor.py').write_text(optimized)
# Preserve MUX_XOR truth table exactly, unlike a Booth-derived identity.
cell='self._gate("MUX_XOR", generated_one, self._bit(m, k, zero), two, self._bit(m, k - 1, zero), cell_neg)'
expr='self._or(self._and(generated_one, self._bit(m, k, zero)), self._and(two, self._bit(m, k - 1, zero)))'
(folder/'trial_exact_expansion.py').write_text(parent.replace(cell, 'self._xor(cell_neg, '+expr+')'))
(folder/'trial_expansion_native.py').write_text(parent.replace(cell, 'self._gate("XOR", cell_neg, '+expr+')'))
expanded=parent.replace(cell, 'self._xor(cell_neg, '+expr+')')
# Correct G signals are already present in the weighted columns. Node indices
# 414/415 shift when a local Booth cell is expanded, unlike their semantics.
expanded=expanded.replace('''        del columns[4][4]
        del columns[4][3]
        # X refers to nodes in the original pre-compression prefix.
        g_0 = 414
        g_1 = 415
        g_6 = self._gate('OR', g_0, g_1)''', '''        g_6 = columns[4][3]  # The removed OR's two original AND branches.
        del columns[4][4]
        del columns[4][3]''')
expanded=expanded.replace('''        del columns[4][4]
        del columns[4][3]
        del columns[4][2]
        # X refers to nodes in the original pre-compression prefix.
        g_0 = 230''', '''        g_0 = columns[4][2]  # Retain the actual removed AB partial product.
        del columns[4][4]
        del columns[4][3]
        del columns[4][2]''')
(folder/'trial_structural.py').write_text(expanded)
# The two parent files are identical. Use one backbone, and eliminate the
# intermediate compensation wrapper without changing slot order.
start=expanded.index('    def _product_columns_before_compensation_previous(')
end=expanded.index('    def _product_columns(',start)
block=expanded[start:end]
flatten=expanded[:start]+expanded[end:]
flatten=flatten.replace('columns = self._product_columns_before_compensation_previous(a, b, c, d, zero, one)', '''columns = self._product_columns_before_compensation(a, b, c, d, zero, one)
        # Carry correction for the two removed CD weight-four slots.
        g_6 = columns[4][3]
        del columns[4][4]
        del columns[4][3]
        columns[5].append(g_6)''')
(folder/'trial_flatten_helpers.py').write_text(flatten)
# On these Booth cells the selectors are mutually exclusive. The correction
# is negative & (one|two), and both selected terms can share the negative bit.
# Retain the original output truth table: XOR has priority even at zero digit.
booth='self._xor(cell_neg, '+expr+')'
for name, replacement in {
 'factor_neg': 'self._xor(cell_neg, self._or(self._and(generated_one, self._bit(m, k, zero)), self._and(two, self._bit(m, k - 1, zero))))',
 'mux_sop': 'self._or(self._and(generated_one, self._xor(negative, self._bit(m, k, zero))), self._and(two, self._xor(negative, self._bit(m, k - 1, zero))))',
}.items():
 (folder/('trial_'+name+'.py')).write_text(flatten.replace(booth,replacement))
# Restrict the three-input Boolean factoring to the original gates: test
# whether its factoring aids the expanded cell or merely creates cost.
start=expanded.index('    def xor_operands(')
end=expanded.index('    def _product_columns_before_compensation_previous(', start)
(folder/'trial_no_and_override.py').write_text(expanded[:start]+expanded[end:])
# Limit the local XOR rewrite to Booth product generation (not adders).
start=expanded.index('    def _xor(self, a, b):')
end=expanded.index('    def _one_product_columns(', start)
(folder/'trial_native_exact.py').write_text(expanded[:start]+expanded[end:])
# Local restructuring of the final carry chain: explicit library reference
# half/full adders where the parent's custom low-column OR is not needed.
needle='''                outputs.append(self._or(bucket[0], carry) if col < 7 else self._xor(bucket[0], carry))'''
assert needle in expanded
(folder/'trial_low_xor.py').write_text(expanded.replace(needle, '                outputs.append(self._xor(bucket[0], carry))'))
# The full-adder's internal XNOR can be expressed with a native XOR;
# this targets both the compression tree and the output chain locally.
fa='''    def _fa(self, a, b, cin):
        ac = self._and(a, cin)
        aoc = self._or(a, cin)
        xn = self._not(self._gate("XOR", a, cin))
        b_or_xn = self._or(b, xn)
        total = self._or(self._not(b_or_xn), self._and(b, xn))
        carry = self._and(aoc, b_or_xn)
        return total, carry

'''
pos=expanded.index('    def _one_product_columns(')
(folder/'trial_fa_xor.py').write_text(expanded[:pos]+fa+expanded[pos:])
