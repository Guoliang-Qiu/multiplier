"""Generate controlled variants from the primitive-only parent backbone."""
from pathlib import Path
base = Path(__file__).with_name('trial_b.py').read_text()
variants = {}
# Parent A's selective higher-column constant compensation and deletion.
needle = '        del columns[4][1]\n        columns[4].append(one)\n        return columns'
variants['fused_comp'] = base.replace(needle, '        del columns[4][1]\n        columns[4].append(one)\n        # Parent A: substitute a constant at the weighted column-ten slot.\n        del columns[10][10]\n        columns[10].append(one)\n        return columns')
# Parent A's simplified upper sign-row XOR and top sign-extension sharing.
old = '                    val = self._or(self._and(generated_one, mk), self._and(negative, self._not(mk)))'
new = '                    active = self._or(generated_one, negative)\n                    val = self._and(active, self._not(self._xor(q[7], mk)))'
variants['sign_row'] = base.replace(old,new).replace('                        val = self._or(self._and(generated_one, get_xor(k)), self._and(two, get_xor(k - 1)))','                        val = (self._and(self._or(generated_one, two), get_xor(k - 1))\n                               if k == q_bits_of_step - 1 and step < 4 else\n                               self._or(self._and(generated_one, get_xor(k)), self._and(two, get_xor(k - 1))))')
start = variants['sign_row'].index('        for m, q in ((a, b), (c, d)):')
end = variants['sign_row'].index('        # Handoff-specific G selector', start)
variants['sign_row'] = variants['sign_row'][:start] + variants['sign_row'][end:]
variants['sign_row_comp'] = variants['sign_row'].replace(needle, variants['fused_comp'][variants['fused_comp'].index('        del columns[4][1]'):variants['fused_comp'].index('        return columns', variants['fused_comp'].index('        del columns[4][1]'))]+'        return columns')
# Change the output carry region only: pop sums at discarded columns; preserve carry.
variants['carry_only'] = base.replace('                if col == 3 and compressor_index <= 1:', '                if col == 3 and compressor_index <= 1:')
# Full adder realization: share majority and generate XOR sum from half adder.
needle_fa = '    def _product_columns(self, a, b, c, d, zero, one):'
fa = '''    def _fa(self, a, b, cin):
        """Factor the local compressor carry through its shared two-input parity."""
        ab = self._xor(a, b)
        total = self._xor(ab, cin)
        carry = self._or(self._and(a, b), self._and(ab, cin))
        return total, carry

'''
variants['fa_parity'] = base.replace(needle_fa,fa+needle_fa)
variants['drop_zero'] = base.replace('        cols[4][4] = zero','        del cols[4][4]')
variants['drop_zero_comp'] = variants['drop_zero'].replace(needle, '        del columns[4][1]\n        columns[4].append(one)\n        del columns[10][10]\n        columns[10].append(one)\n        return columns')
variants['carry_low'] = base.replace('                if col == 3 and compressor_index <= 1:', '                if col == 3 and compressor_index <= 1:').replace('            else:\n                total, carry = self._add3(bucket[0], bucket[1], carry)\n                outputs.append(total)','            elif col < 6:\n                x, y = bucket\n                carry = self._or(self._and(x, y), self._and(carry, self._or(x, y)))\n                outputs.append(zero)\n            else:\n                total, carry = self._add3(bucket[0], bucket[1], carry)\n                outputs.append(total)')
variants['no_g'] = base.replace('if step in (1, 2) and 3 <= k <= 8 and k < q_bits_of_step - 1:', 'if False:')
variants['no_g_drop'] = variants['no_g'].replace('        cols[4][4] = zero','        del cols[4][4]')
variants['drop10'] = variants['no_g'].replace(needle, '        del columns[4][1]\n        columns[4].append(one)\n        del columns[10][10]\n        return columns')
variants['drop10_comp'] = variants['no_g'].replace(needle, '        del columns[4][1]\n        columns[4].append(one)\n        del columns[10][10]\n        columns[10].append(one)\n        return columns')
variants['remove4one'] = variants['no_g'].replace('    EXTRA_ONE = {4: 1}','    EXTRA_ONE = {}')
variants['a_carry'] = variants['no_g'].replace('if col < 7 else self._xor(bucket[0], carry)', 'if col <= 6 else self._xor(bucket[0], carry)').replace('            else:\n                total, carry = self._add3(bucket[0], bucket[1], carry)\n                outputs.append(total)', '            elif col < 6:\n                x, y = bucket\n                carry = self._or(self._and(x, y), self._and(carry, self._or(x, y)))\n                outputs.append(zero)\n            else:\n                total, carry = self._add3(bucket[0], bucket[1], carry)\n                outputs.append(total)')
variants['a_carry_comp'] = variants['a_carry'].replace(needle, '        del columns[4][1]\n        columns[4].append(one)\n        del columns[10][10]\n        columns[10].append(one)\n        return columns')
variants['no_factor'] = variants['no_g'].replace('        if kind in (\'OR\', \'AND\') and len(inputs) == 2:', '        if False:')
variants['no_absorb'] = variants['no_g'].replace('    _USE_ABSORPTION = True', '    _USE_ABSORPTION = False')
variants['no_custom_and'] = variants['no_g']
pos = variants['no_custom_and'].index('    def xor_operands(')
end = variants['no_custom_and'].index('    def _product_columns(', pos)
variants['no_custom_and'] = variants['no_custom_and'][:pos] + variants['no_custom_and'][end:]
variants['no_factor_and'] = variants['no_factor']
pos = variants['no_factor_and'].index('    def xor_operands(')
end = variants['no_factor_and'].index('    def _product_columns(', pos)
variants['no_factor_and'] = variants['no_factor_and'][:pos] + variants['no_factor_and'][end:]
for perm in ('bac', 'bca', 'cab', 'cba', 'acb'):
    names = {'a':'a','b':'b','c':'cin'}
    new_args = ', '.join(names[ch] for ch in perm)
    variants['perm_'+perm] = variants['no_g'].replace(needle_fa, '    def _fa(self, a, b, cin):\n        """Reorder exact local compressor inputs to expose shared terms."""\n        return super()._fa('+new_args+')\n\n'+needle_fa)
variants['native_xor'] = variants['no_g'].replace('        return self._and_absorb(either, self._not(both))','        return self._gate("XOR", a, b)')
variants['native_pp'] = variants['no_g'].replace('        cols: list[list[int]] = [[] for _ in range(OUT_WIDTH)]', '        self._stage_pp = True\n        cols: list[list[int]] = [[] for _ in range(OUT_WIDTH)]').replace('        return cols\n\n    def _product_columns_before_compensation', '        self._stage_pp = False\n        return cols\n\n    def _product_columns_before_compensation').replace('        both = self._and(a, b)','        if getattr(self, "_stage_pp", False):\n            return self._gate("XOR", a, b)\n        both = self._and(a, b)')
variants['native_compress'] = variants['no_g'].replace('        all_columns = self._columns\n        zero, one = (self._zero, self._one)\n        for col in range(OUT_TOTAL):', '        self._stage_compress = True\n        all_columns = self._columns\n        zero, one = (self._zero, self._one)\n        for col in range(OUT_TOTAL):',1).replace('    def _build_outputs(self):','    def _build_outputs(self):\n        self._stage_compress = False').replace('        both = self._and(a, b)','        if getattr(self, "_stage_compress", False):\n            return self._gate("XOR", a, b)\n        both = self._and(a, b)')
fa_forms = {
 'majority_xor': 'ab = self._and(a, b)\n        ao = self._or(a, b)\n        p = self._and(ao, self._not(ab))\n        return self._xor(p, cin), self._or(ab, self._and(p, cin))',
 'majority_mux': 'ab = self._and(a, b)\n        ao = self._or(a, b)\n        p = self._and(ao, self._not(ab))\n        return self._xor(p, cin), self._and(ao, self._or(ab, cin))',
 'nand_parity': 'ab = self._and(a, b)\n        ao = self._or(a, b)\n        p = self._or(ab, self._not(ao))\n        return self._not(self._xor(p, cin)), self._or(ab, self._and(self._not(p), cin))',
 'or3_majority': 'ac = self._and(a, cin)\n        bc = self._and(b, cin)\n        ab = self._and(a, b)\n        p = self._xor(a, b)\n        return self._xor(p, cin), self._or(ab, self._or(ac, bc))',
}
for name, body in fa_forms.items():
    variants['fa_'+name] = variants['no_g'].replace(needle_fa, '    def _fa(self, a, b, cin):\n        """Alternative construction-time full-adder realization."""\n        '+body+'\n\n'+needle_fa)
variants['xor_sop'] = variants['no_g'].replace('        both = self._and(a, b)\n        either = self._or(a, b)\n        return self._and_absorb(either, self._not(both))','        return self._or(self._and(a, self._not(b)), self._and(b, self._not(a)))')
variants['xor_nor'] = variants['no_g'].replace('        both = self._and(a, b)\n        either = self._or(a, b)\n        return self._and_absorb(either, self._not(both))','        return self._not(self._or(self._and(a, b), self._not(self._or(a, b))))')
variants['minimal_gate'] = variants['no_g']
pos = variants['minimal_gate'].index('    def _gate(')
end = variants['minimal_gate'].index('    @staticmethod\n    def _bit(', pos)
variants['minimal_gate'] = variants['minimal_gate'][:pos] + variants['minimal_gate'][end:]
for name, text in variants.items():
    Path(__file__).with_name(name+'.py').write_text(text)
