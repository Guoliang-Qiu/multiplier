"""Generate local, stage-preserving fusion trials under this experiment directory."""
from pathlib import Path
root = Path('/home/guoliang/multiplier')
a = (root/'generations/15/candidate_g0015_-57.711990_970.2_91.py').read_text()
b = (root/'generations/15/candidate_g0015_-57.675340_950_93.py').read_text()
out = root/'experiments/15/candidate_g0015_0009'
old_gate = a[a.index('    def _gate('):a.index('    @staticmethod',a.index('    def _gate('))]
new_gate = b[b.index('    def _gate('):b.index('    @staticmethod',b.index('    def _gate('))]
and_code = b[b.index('    def xor_operands('):b.index('    def _product_columns(', b.index('    def xor_operands('))]
variants = {
 'factor': a.replace(old_gate,new_gate),
 'booth': a.replace('    def _product_columns(self,', and_code+'    def _product_columns(self,'),
 'carry4': a.replace('MAJ_COLS = (0, 1, 2, 3)', 'MAJ_COLS = (0, 1, 2, 3, 4)'),
 'factor_booth': a.replace(old_gate,new_gate).replace('    def _product_columns(self,',and_code+'    def _product_columns(self,'),
 'factor_carry4': a.replace(old_gate,new_gate).replace('MAJ_COLS = (0, 1, 2, 3)', 'MAJ_COLS = (0, 1, 2, 3, 4)'),
 'booth_carry4': a.replace('    def _product_columns(self,',and_code+'    def _product_columns(self,').replace('MAJ_COLS = (0, 1, 2, 3)', 'MAJ_COLS = (0, 1, 2, 3, 4)'),
 'all': a.replace(old_gate,new_gate).replace('    def _product_columns(self,',and_code+'    def _product_columns(self,').replace('MAJ_COLS = (0, 1, 2, 3)', 'MAJ_COLS = (0, 1, 2, 3, 4)'),
 'absorb_xor': a.replace('return self._and(either, self._not(both))', 'return self._and_absorb(either, self._not(both))'),
 'carry_output_fused': a.replace(old_gate,new_gate).replace('    def _product_columns(self,',and_code+'    def _product_columns(self,').replace('                total, carry = self._add3(bucket[0], bucket[1], carry)\n                outputs.append(total)', '                if col < 6:\n                    x, y = bucket\n                    carry = self._or(self._and(x, y), self._and(carry, self._or(x, y)))\n                    total = zero\n                else:\n                    total, carry = self._add3(bucket[0], bucket[1], carry)\n                outputs.append(total)'),
 'primitive_fused': a.replace(old_gate,new_gate).replace('    def _product_columns(self,',and_code+'    def _product_columns(self,').replace('self._gate("MUX_XOR", one, self._bit(m_bits, k, zero), two, self._bit(m_bits, k - 1, zero), cell_neg)', 'self._xor(self._or(self._and(one, self._bit(m_bits, k, zero)), self._and(two, self._bit(m_bits, k - 1, zero))), cell_neg)'),
 'primitive_b': b.replace('self._gate("MUX_XOR", generated_one, self._bit(m, k, zero), two, self._bit(m, k - 1, zero), cell_neg)', 'self._xor(self._or(self._and(generated_one, self._bit(m, k, zero)), self._and(two, self._bit(m, k - 1, zero))), cell_neg)'),
 'native_mux_b': b.replace('self._gate("MUX_XOR", generated_one, self._bit(m, k, zero), two, self._bit(m, k - 1, zero), cell_neg)', 'super()._xor(self._or(self._and(generated_one, self._bit(m, k, zero)), self._and(two, self._bit(m, k - 1, zero))), cell_neg)'),
 'native_mux_fused': a.replace(old_gate,new_gate).replace('    def _product_columns(self,',and_code+'    def _product_columns(self,').replace('self._gate("MUX_XOR", one, self._bit(m_bits, k, zero), two, self._bit(m_bits, k - 1, zero), cell_neg)', 'super()._xor(self._or(self._and(one, self._bit(m_bits, k, zero)), self._and(two, self._bit(m_bits, k - 1, zero))), cell_neg)'),
 'native_all_b': b.replace('    def _xor(self, a, b):\n        # Expose shared absorption context to tap2\'s gate cache.\n        both = self._and(a, b)\n        either = self._or(a, b)\n        return self._and_absorb(either, self._not(both))\n\n', '').replace('self._gate("MUX_XOR", generated_one, self._bit(m, k, zero), two, self._bit(m, k - 1, zero), cell_neg)', 'self._xor(self._or(self._and(generated_one, self._bit(m, k, zero)), self._and(two, self._bit(m, k - 1, zero))), cell_neg)'),
 'native_all_a': a.replace('    def _xor(self, a, b):\n        both = self._and(a, b)\n        either = self._or(a, b)\n        return self._and(either, self._not(both))\n\n','').replace(old_gate,new_gate).replace('    def _product_columns(self,',and_code+'    def _product_columns(self,').replace('self._gate("MUX_XOR", one, self._bit(m_bits, k, zero), two, self._bit(m_bits, k - 1, zero), cell_neg)', 'self._xor(self._or(self._and(one, self._bit(m_bits, k, zero)), self._and(two, self._bit(m_bits, k - 1, zero))), cell_neg)'),
 'b_nomux': b.replace('if step < 3 and (step > 0 or k > 5) and k < q_bits_of_step - 1:', 'if False:'),
 'a_nomux': a.replace(old_gate,new_gate).replace('    def _product_columns(self,',and_code+'    def _product_columns(self,').replace('if step in (0, 1, 2) and 3 <= k <= 8 and k < q_bits_of_step - 1:', 'if False:'),
 'b_mux': b.replace('if step < 3 and (step > 0 or k > 5) and k < q_bits_of_step - 1:', 'if step < 3 and k < q_bits_of_step - 1:'),
}
for name,text in variants.items():
    (out/f'{name}.py').write_text(text)
    print(name)
