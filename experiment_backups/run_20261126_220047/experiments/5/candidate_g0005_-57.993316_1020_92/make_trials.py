"""Generate local architecture experiments only; never modify parent candidates."""
from pathlib import Path
A = Path('/home/guoliang/multiplier/generations/5/candidate_g0005_-57.993316_996.8_92.py').read_text()
B = Path('/home/guoliang/multiplier/generations/5/candidate_g0005_-58.349556_1061.2_101.py').read_text()
out = Path(__file__).resolve().parent
# Expand the three original multiplexing expressions into permitted gates.
A = A.replace('self._mux_xor(one, m_bits[2], two, p,\n                                  self._and(one, q_bits[2 * step + 1]))', 'self._xor(self._or(self._and(one, m_bits[2]), self._and(two, p)),\n                              self._and(one, q_bits[2 * step + 1]))')
A = A.replace('self._mux_xor(one, self._bit(m_bits, k, zero),\n                                            two, self._bit(m_bits, k - 1, zero), cell_neg)', 'self._xor(self._or(self._and(one, self._bit(m_bits, k, zero)),\n                                                  self._and(two, self._bit(m_bits, k - 1, zero))), cell_neg)')
A = A.replace('self._mux_xor(d[1], d[0], d[1],\n                                        self._not(c[2]), self._and(d[0], c[3]))', 'self._xor(self._and(d[1], self._or(d[0], self._not(c[2]))),\n                                  self._and(d[0], c[3]))')
assert '_mux_xor(' not in A
# B cell one independent helper cannot be inherited: AND/OR/XOR only.
B = B.replace('self._gate("MUX_XOR", generated_one, self._bit(m, k, zero), two, self._bit(m, k - 1, zero), cell_neg)', 'self._xor(self._or(self._and(generated_one, self._bit(m, k, zero)),\n                                                  self._and(two, self._bit(m, k - 1, zero))), cell_neg)')
assert '"MUX_XOR"' not in B
(out/'a_expand.py').write_text(A)
(out/'b_expand.py').write_text(B)
# Transfer B's XOR realization to A, to enable Boolean sharing in the wide partial-product and adder cones.
start = B.index('    def _xor(self, a, b):')
stop = B.index('    def _one_product_columns', start)
a_xor = A.replace('    def _one_product_columns', B[start:stop]+'    def _one_product_columns', 1)
(out/'a_xor.py').write_text(a_xor)
# Alternative A compression chooses the reference reverse ordering, exposing distinct sharing opportunities.
start = a_xor.index('    def _compress_columns(self):')
stop = a_xor.index('    def _build_outputs(self):', start)
ref = a_xor[:start]+'''    def _compress_columns(self):
        # Reverse-order compressor tree, unlike the earliest-triplet backbone.
        self._compress_columns_reference()

'''+a_xor[stop:]
(out/'a_xor_ref.py').write_text(ref)
# B architecture with A's exact output-adder carry handling: no rounding behavior change except intentional bit-5 fix.
start = A.index('    def _build_outputs(self):')
stop = A.index('    def _product_columns(self,', start)
trans = B[:B.index('    def _build_outputs(self):')]+A[start:stop]+B[B.index('def build_circuit():'):]
(out/'b_output.py').write_text(trans)
print('generated variants')
