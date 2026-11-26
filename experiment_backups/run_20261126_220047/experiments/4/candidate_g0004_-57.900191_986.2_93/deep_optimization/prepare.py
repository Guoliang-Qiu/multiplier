"""Prepare isolated bounded construction-time source variants from frozen parent."""
from pathlib import Path
src = Path('/home/guoliang/multiplier/experiments/4/candidate_g0004_0008/parent.py').read_text()
out = Path('/home/guoliang/multiplier/experiments/4/candidate_g0004_0008/deep_optimization')
variants = {
    'step3_mux': [("step in (1, 2) and 3 <= k <= 8", "step in (1, 2, 3) and 3 <= k <= 8")],
    'step1_mux_only': [("step in (1, 2) and 3 <= k <= 8", "step == 1 and 3 <= k <= 8")],
    'step2_mux_only': [("step in (1, 2) and 3 <= k <= 8", "step == 2 and 3 <= k <= 8")],
    'step4_original': [("new = self._and(active, self._not(self._xor(q[7], m[k])))", "new = old")],
    'step4_original_a': [("new = self._and(active, self._not(self._xor(q[7], m[k])))", "new = old if m is a else self._and(active, self._not(self._xor(q[7], m[k])))")],
    'step4_original_c': [("new = self._and(active, self._not(self._xor(q[7], m[k])))", "new = old if m is c else self._and(active, self._not(self._xor(q[7], m[k])))")],
    'xor_kit': [("    def _xor(self, a, b):\n        both = self._and(a, b)\n        either = self._or(a, b)\n        return self._and(either, self._not(both))\n", "    # Use shared tap2 XOR cell in the selected product and adder cones.\n")],
}
for name, edits in variants.items():
    result = src
    for before, after in edits:
        assert result.count(before) == 1, (name, before)
        result = result.replace(before, after)
    (out / (name + '.py')).write_text(result)

for name, old, new in (
    ('native_step4_xor', 'self._xor(q[7], m[k])', 'self._gate("XOR", q[7], m[k])'),
    ('native_step0_xor', 'self._xor(b[1], a[4])', 'self._gate("XOR", b[1], a[4])'),
    ('native_step0_xor2', 'self._xor(b[1], a[3])', 'self._gate("XOR", b[1], a[3])'),
    ('native_get_xor', 'self._xor(q_bits[2 * step + 1], self._bit(m_bits, k, zero))', 'self._gate("XOR", q_bits[2 * step + 1], self._bit(m_bits, k, zero))'),
    ('native_selector_xor', 'self._xor(m, low)', 'self._gate("XOR", m, low)'),
):
    assert src.count(old) >= 1
    (out / (name + '.py')).write_text(src.replace(old, new))

# a selected 3:2 compressor's low-weight sum while preserving its exact carry.
for bit in (5, 6, 8, 9, 10):
    name = f'output_or_below_{bit}'
    old = 'self._or(bucket[0], carry) if col < 7 else self._xor(bucket[0], carry)'
    assert src.count(old) == 1
    (out / (name + '.py')).write_text(src.replace(old, f'self._or(bucket[0], carry) if col < {bit} else self._xor(bucket[0], carry)'))
for col in (4, 5, 6):
    for index in (0, 1, 2):
        name = f'carry_only_{col}_{index}'
        before = '                compressor_index += 1\n                all_columns[col].append(total)'
        after = f'                if col == {col} and compressor_index == {index}:\n                    total = zero  # local low-weight sum omission; exact carry retained\n                compressor_index += 1\n                all_columns[col].append(total)'
        assert src.count(before) == 1
        (out / (name + '.py')).write_text(src.replace(before, after))
        for choice in ('x0', 'x1', 'x2', 'self._and(x0, x1)', 'self._or(x0, x1)'):
            label = choice.replace('self._and(x0, x1)', 'and01').replace('self._or(x0, x1)', 'or01')
            name = f'approx_sum_{col}_{index}_{label}'
            (out / (name + '.py')).write_text(src.replace(before, after.replace('total = zero', f'total = {choice}')))
