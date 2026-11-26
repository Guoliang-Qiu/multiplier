"""Construct self-contained stage-correct trial variants from inspected parent."""
from pathlib import Path
source = Path('/home/guoliang/multiplier/generations/15/candidate_g0015_-57.852783_968_93.py').read_text()
base = Path(__file__).resolve().parent
# No MUX_XOR allowed in the child: use the existing shared sign/data XOR
# decomposition of Booth cells instead of the five-input macro.
old = '''                        val = self._gate("MUX_XOR", generated_one, self._bit(m, k, zero), two, self._bit(m, k - 1, zero), cell_neg)'''
new = '''                        val = self._or(self._and(generated_one, get_xor(k)), self._and(two, get_xor(k - 1)))'''
assert source.count(old) == 1
source = source.replace(old, new)
# Remove the now unused local guard computation and branch bookkeeping.
source = source.replace('''                        cell_neg = negative if step == 0 else self._and(negative, self._not(self._and(generated_m, low)))\n''', '')
source = source.replace('''                        # Shared kit port order: (a, b, c, d, e).\n''','')
source = source.replace('''                        # Factor the Booth nonzero guard at the row cell.\n''','')
source = source.replace('''                        # Zero digit has an all-zero row; preserve original Booth semantics.\n''','')
source = source.replace('''                    if step < 3 and (step > 0 or k > 5) and k < q_bits_of_step - 1:\n                        val = self._or(self._and(generated_one, get_xor(k)), self._and(two, get_xor(k - 1)))\n                    else:\n                        val = self._or(self._and(generated_one, get_xor(k)), self._and(two, get_xor(k - 1)))''','''                    val = self._or(self._and(generated_one, get_xor(k)), self._and(two, get_xor(k - 1)))''')
assert 'MUX_XOR' not in source
source = source.replace('984-cost exact top-row reuse, including the k=2 boundary term.', 'Constructed Booth rows with shared sign XOR and local carry-only compression.')
(base / 'trial0.py').write_text(source)
# Stage-correct variant of parent1 idea: perform the pair deletion and
# observation carry during compression rather than during product generation.
start = source.index('        # Retained observation input_0 models original slot (4, 2).')
end = source.index('        return cols', start)
source1 = source[:start] + '''        # Keep all weighted partial products until compression.\n        return cols\n''' + source[end + len('        return cols\n'):]
source1 = source1.replace('    SIDE_MASK = 0', '    SIDE_MASK = 2')
source1 = source1.replace('''        for col in range(OUT_TOTAL):\n            compressor_index = 0''','''        # Approximate low-column two-bit observation transferred from parent 1.\n        # Both source bits remain in the pre-compression slot count.\n        obs0, obs1 = all_columns[4][0], all_columns[4][2]\n        del all_columns[4][2]\n        del all_columns[4][0]\n        all_columns[5].append(self._or(obs0, obs1))\n        for col in range(OUT_TOTAL):\n            compressor_index = 0''')
(base / 'trial1.py').write_text(source1)
# Shift the carry-only last-step to column 6 as well; its sum feeds output6
# and therefore must remain. Instead optimize select first-row XOR sharing.
source2 = source1.replace('''        return self._and_absorb(either, self._not(both))''','''        return self._and(either, self._not(both))''')
(base / 'trial2.py').write_text(source2)
# Variant retaining the observation and only changing stage-correct side trim.
(base / 'trial3.py').write_text(source.replace('    SIDE_MASK = 0', '    SIDE_MASK = 2'))
