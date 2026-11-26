"""Generate controlled, standalone trial variants from the eligible parent."""
from pathlib import Path
ROOT = Path('/home/guoliang/multiplier')
TRIAL = ROOT / 'experiments/7/candidate_g0007_0009'
parent = (ROOT / 'generations/7/candidate_g0007_-58.026732_970.2_93.py').read_text()
assert parent.count('val = self._gate("MUX_XOR", generated_one, self._bit(m, k, zero), two, self._bit(m, k - 1, zero), cell_neg)') == 1
parent = parent.replace('val = self._gate("MUX_XOR", generated_one, self._bit(m, k, zero), two, self._bit(m, k - 1, zero), cell_neg)', 'val = self._xor(cell_neg, self._or(self._and(generated_one, self._bit(m, k, zero)), self._and(two, self._bit(m, k - 1, zero))))')
parent = parent.replace('"""984-cost exact top-row reuse, including the k=2 boundary term.\n\nThe k=0/1 terms have specialized correction semantics and are not rewritten.\nOnly tap2 is required; no candidate or experiment imports.\n"""', '"""Locally factored two-product Booth multiplier with primitive-only gates.\n\nTop-row selection is shared, AB column-4 boundary G is approximated, and\nlow-column carry-only compression preserves the useful rounding boundary.\nOnly shared tap2 is required.\n"""')
parent = parent.replace('from tools.circuit_kit.circuit.multiplier.tap2_9bit_multiplier import Circuit, MultiplierCircuit, WIDTH, OUT_WIDTH, OUT_TOTAL', 'from tools.circuit_kit.circuit.multiplier.tap2_9bit_multiplier import MultiplierCircuit, WIDTH, OUT_WIDTH, OUT_TOTAL')
parent = parent.replace('                        # Shared kit port order: (a, b, c, d, e).\n', '                        # Primitive Boolean decomposition of the row-cell selector.\n')
(TRIAL / 'primitive_parent.py').write_text(parent)
fusion = parent.replace('        return cols\n\n    def _compress_columns(self):', '        # Parent-1 low-boundary substitution, retaining parent-2 selector sharing.\n        del cols[4][2]\n        cols[4].append(a[0])\n        return cols\n\n    def _compress_columns(self):')
assert fusion != parent
(TRIAL / 'fused.py').write_text(fusion)

# Gate-level variants preserve the row-cell Boolean function. In the compressed
# cone the low-column discarded sum permits a cheaper shared majority carry.
variants = {
    'top_xor': fusion.replace('active = self._or(pos, neg)', 'active = self._xor(q[8], q[7])'),
    'top_mux': fusion.replace('new = self._and(active, self._not(self._xor(q[7], m[k])))', 'new = self._or(self._and(pos, m[k]), self._and(neg, self._not(m[k])))'),
    'row_direct': fusion.replace('val = self._xor(cell_neg, self._or(self._and(generated_one, self._bit(m, k, zero)), self._and(two, self._bit(m, k - 1, zero))))', 'val = self._or(self._and(generated_one, get_xor(k)), self._and(two, get_xor(k - 1)))'),
    'carry_factored': fusion.replace('carry = self._or(self._and(x0, x1), self._and(x2, self._or(x0, x1)))', 'carry = self._and(self._or(x0, x2), self._or(x1, self._and(x0, x2)))'),
    'carry_order': fusion.replace('carry = self._or(self._and(x0, x1), self._and(x2, self._or(x0, x1)))', 'carry = self._or(self._and(x0, x2), self._and(x1, self._or(x0, x2)))'),
    'row_xor_native': fusion.replace('return self._and_absorb(either, self._not(both))', 'return super()._xor(a, b)'),
}
for name, content in variants.items():
    assert content != fusion, name
    (TRIAL / f'{name}.py').write_text(content)

# Local factoring of active high Booth row cells: use guarded negative term
# instead of constructing two distinct XOR terms per data bit.
for selector in ('step3', 'step0', 'all'):
    body = variants['row_direct']
    target = '                    else:\n                        val = self._or(self._and(generated_one, get_xor(k)), self._and(two, get_xor(k - 1)))'
    condition = {'step3': 'step == 3', 'step0': 'step == 0', 'all': 'step in (0, 3)'}[selector]
    replacement = ('                    elif ' + condition + ' and 3 <= k <= 8:\n'
                   '                        cell_neg = self._and(negative, self._not(self._and(generated_m, low)))\n'
                   '                        val = self._xor(cell_neg, self._or(self._and(generated_one, self._bit(m, k, zero)), self._and(two, self._bit(m, k - 1, zero))))\n'
                   '                    else:\n'
                   '                        val = self._or(self._and(generated_one, get_xor(k)), self._and(two, get_xor(k - 1)))')
    assert target in body
    body = body.replace(target, replacement)
    (TRIAL / f'row_{selector}.py').write_text(body)

# Delete one explicit low-column partial-product slot after construction, before
# compression. This changes the arithmetic approximation and slot count.
for col in (4, 5, 6, 7, 8):
    for idx in range({4: 7, 5: 6, 6: 8, 7: 8, 8: 10}[col]):
        source = variants['row_direct']
        marker = '        # Parent-1 low-boundary substitution, retaining parent-2 selector sharing.\n'
        assert marker in source
        source = source.replace(marker, f'        # Deliberately truncate partial-product column {col} slot {idx}.\n        del cols[{col}][{idx}]\n' + marker)
        (TRIAL / f'drop_{col}_{idx}.py').write_text(source)

baseline = variants['row_direct']
alt_xors = {
    'xor_sop': 'return self._or(self._and(a, self._not(b)), self._and(b, self._not(a)))',
    'xor_nor': 'return self._not(self._or(self._and(a, b), self._not(self._or(a, b))))',
    'xor_xnor': 'return self._or(self._and(a, b), self._and(self._not(a), self._not(b)))',
}
for name, expr in alt_xors.items():
    content = baseline.replace('return self._and_absorb(either, self._not(both))', expr if name != 'xor_xnor' else 'return self._not(' + expr.removeprefix('return ') + ')')
    (TRIAL / f'{name}.py').write_text(content)

# Constant-aware final ripple carry: ripple XOR below the Q4.7 boundary is
# dead, while above it the exact sum is necessary. Probe simple factoring.
# The primitive-only direct row expression is Boolean-identical to the original
# MUX_XOR cell; vary only one active cone at a time.
for name, old, new in (
    ('fa_native_sum', 'total = self._or(self._not(b_or_xn), self._and(b, xn))', 'total = self._xor(b, self._not(xn))'),
    ('fa_alt_carry', 'carry = self._and(aoc, b_or_xn)', 'carry = self._or(ac, self._and(b, aoc))'),
    ('ha_native_sum', 'total = self._and(self._or(a, b), self._not(carry))', 'total = self._xor(a, b)'),
    ('row_neg_simple', 'cell_neg = self._and(negative, self._not(self._and(generated_m, low)))', 'cell_neg = self._and(negative, self._not(generated_one))'),
    ('step3_xor', 'val = self._or(self._and(generated_one, get_xor(k)), self._and(two, get_xor(k - 1)))', 'val = self._or(self._and(generated_one, self._xor(negative, self._bit(m, k, zero))), self._and(two, self._xor(negative, self._bit(m, k - 1, zero))))'),
    ('output_ha', 'carry = self._and(bucket[0], carry)', 'carry = self._and_absorb(bucket[0], carry)'),
    ('top_shared_not', 'new = self._and(active, self._not(self._xor(q[7], m[k])))', 'new = self._and(active, self._xor(self._not(q[7]), m[k]))'),
    ('row_and_absorb', 'val = self._or(self._and(generated_one, get_xor(k)), self._and(two, get_xor(k - 1)))', 'val = self._or_absorb(self._and(generated_one, get_xor(k)), self._and(two, get_xor(k - 1)))'),
):
    if old in baseline:
        (TRIAL / f'probe_{name}.py').write_text(baseline.replace(old, new))
for name, old, new in (
    ('no_factor', "if getattr(self, '_product_factor_active', False) and kind", "if False and getattr(self, '_product_factor_active', False) and kind"),
    ('no_absorb', 'absorption=absorption or self._USE_ABSORPTION', 'absorption=absorption'),
    ('factor_always', "if getattr(self, '_product_factor_active', False) and kind", "if kind"),
    ('row4_direct', 'new = self._and(active, self._not(self._xor(q[7], m[k])))', 'new = self._or(self._and(pos, m[k]), self._and(neg, self._not(m[k])))'),
):
    assert old in baseline
    (TRIAL / f'probe_{name}.py').write_text(baseline.replace(old, new))

# Compare native XOR in individual active stages against shared local identity.
for context, predicate in (
    ('product', "getattr(self, '_product_factor_active', False)"),
    ('compress', "getattr(self, '_stage', '') == 'compress'"),
    ('output', "getattr(self, '_stage', '') == 'output'"),
):
    body = baseline.replace('        both = self._and(a, b)\n', f'        if {predicate}:\n            return super()._xor(a, b)\n        both = self._and(a, b)\n')
    if context != 'product':
        body = body.replace('    def _compress_columns(self):\n', "    def _compress_columns(self):\n        self._stage = 'compress'\n")
        body = body.replace('    def _build_outputs(self):\n', "    def _build_outputs(self):\n        self._stage = 'output'\n")
    (TRIAL / f'native_{context}.py').write_text(body)

# Selective low-bit compensation offsets influence the retained bit-six carry.
for col in (3, 4, 5, 6, 7, 8, 9):
    source = baseline.replace('        # Parent-1 low-boundary substitution, retaining parent-2 selector sharing.\n', f'        # Low-bit rounding compensation at weight 2**{col}.\n        cols[{col}].append(one)\n        # Parent-1 low-boundary substitution, retaining parent-2 selector sharing.\n')
    (TRIAL / f'round_{col}.py').write_text(source)
    source_parent = parent.replace('        return cols\n\n    def _compress_columns(self):', f'        # Explicit rounded low-bit compensation at column {col}.\n        cols[{col}].append(one)\n        return cols\n\n    def _compress_columns(self):')
    (TRIAL / f'parent_round_{col}.py').write_text(source_parent)

# Reorder equal-weight operands only in the exact col>=6 compressor region.
# Carries and sums stay exact; the low approximate compressor order is fixed.
for ordering, expression in (
    ('reverse', 'bucket.reverse()'),
    ('node_id', 'bucket.sort()'),
    ('node_id_desc', 'bucket.sort(reverse=True)'),
    ('kind', 'bucket.sort(key=lambda n: self.nodes[n].kind)'),
    ('kind_desc', 'bucket.sort(key=lambda n: self.nodes[n].kind, reverse=True)'),
    ('constants_first', 'bucket.sort(key=lambda n: n not in (zero, one))'),
    ('constants_last', 'bucket.sort(key=lambda n: n in (zero, one))'),
    ('not_first', "bucket.sort(key=lambda n: self.nodes[n].kind != 'NOT')"),
    ('not_last', "bucket.sort(key=lambda n: self.nodes[n].kind == 'NOT')"),
):
    old = '        for col in range(OUT_TOTAL):\n            compressor_index = 0\n'
    new = '        for col in range(OUT_TOTAL):\n            bucket = all_columns[col]\n            if col >= 6:\n                ' + expression + '\n            compressor_index = 0\n'
    assert old in baseline
    (TRIAL / f'order_{ordering}.py').write_text(baseline.replace(old, new))

for ordering, expression in (
    ('reverse', 'all_columns[col].reverse()'),
    ('node_id', 'all_columns[col].sort()'),
    ('node_id_desc', 'all_columns[col].sort(reverse=True)'),
    ('kind', 'all_columns[col].sort(key=lambda n: self.nodes[n].kind)'),
    ('kind_desc', 'all_columns[col].sort(key=lambda n: self.nodes[n].kind, reverse=True)'),
    ('rotate', 'all_columns[col].insert(0, all_columns[col].pop())'),
    ('constants_first', 'all_columns[col].sort(key=lambda n: n not in (zero, one))'),
    ('constants_last', 'all_columns[col].sort(key=lambda n: n in (zero, one))'),
):
    old = '            while len(all_columns[col]) >= 3:\n                x0, x1, x2 ='
    new = '            while len(all_columns[col]) >= 3:\n                if col >= 6:\n                    ' + expression + '\n                x0, x1, x2 ='
    assert old in baseline
    (TRIAL / f'iter_{ordering}.py').write_text(baseline.replace(old, new))

# Narrow XOR implementations: the explicit XOR primitive has cost 3 and may
# avoid sharing or conversely produce cheaper upstream cones for one row.
for step in range(5):
    old = 'mk_xor_list.append(self._xor(q[2 * step + 1], self._bit(m, k, zero)))'
    new = 'mk_xor_list.append((self._gate("XOR", q[2 * step + 1], self._bit(m, k, zero)) if step == ' + str(step) + ' else self._xor(q[2 * step + 1], self._bit(m, k, zero))))'
    assert old in baseline
    (TRIAL / f'xor_mk_{step}.py').write_text(baseline.replace(old, new))
for step in (1, 2, 3):
    old = 'generated_one = self._xor(generated_m, low)'
    new = 'generated_one = (self._gate("XOR", generated_m, low) if step == ' + str(step) + ' else self._xor(generated_m, low))'
    (TRIAL / f'xor_one_{step}.py').write_text(baseline.replace(old, new))

# Parent fusion changes a single col4 slot. Try alternative inexpensive
# observations as explicit low partial-product approximations.
for name, expr in (
    ('zero', 'zero'), ('one', 'one'), ('a1', 'a[1]'),
    ('b0', 'b[0]'), ('b1', 'b[1]'), ('c0', 'c[0]'),
    ('d0', 'd[0]'), ('d1', 'd[1]'),
    ('ab0', 'self._and(a[0], b[0])'), ('ab1', 'self._and(a[1], b[0])'),
    ('cd0', 'self._and(c[0], d[0])'),
):
    source = baseline.replace('        cols[4].append(a[0])', f'        cols[4].append({expr})')
    assert source != baseline
    (TRIAL / f'observe_{name}.py').write_text(source)
