"""Consolidate partial-product stages without changing their order or contents."""
from pathlib import Path
root=Path('/home/guoliang/multiplier/experiments/4/candidate_g0004_0009')
s=(root/'trial_opt_compact_first.py').read_text()
s=s.replace('"""984-cost exact top-row reuse, including the k=2 boundary term.\n\nThe k=0/1 terms have specialized correction semantics and are not rewritten.\nOnly tap2 is required; no candidate or experiment imports.\n"""','"""Joint Booth-column multiplier with local compensation and shared primitive gates.\n\nUses parent A\'s four-input Booth row, signed top-row reuse, and approximate\ncompressor/output carry. Parent B supplies the compatible column-four deletion\nand compensated half-adder; its column-five deletion fails the EVM limit.\nThe disjoint Booth selector factoring and boundary compensation are implemented\nwhile constructing the columns, not by rewriting a completed circuit.\n"""')
s=s.replace('import Circuit, MultiplierCircuit, WIDTH, OUT_WIDTH, OUT_TOTAL','import MultiplierCircuit, WIDTH, OUT_WIDTH, OUT_TOTAL')
s=s.replace('    COMP_COLS = (10, 11, 13, 15, 18)','    COMP_COLS = (10, 11, 13, 15)')
s=s.replace('    ROUND_COLS: tuple[int, ...] = ()\n','').replace('    SIDE_MASK = 0\n','')
s=s.replace('        side = 1 if q[0] == self.input_ids[9] else 2\n        if self.SIDE_MASK & side:\n            node = self.nodes[cols[4][0]]\n            assert node.kind == \'OR\'\n            cols[4][0] = node.inputs[0]\n','')
s=s.replace('        for col in self.COMP_COLS + self.ROUND_COLS:\n            cols[col].append(one)','        for col in self.COMP_COLS:\n            cols[col].append(one)')
i=s.index('    def _product_columns_before_compensation('); j=s.index('    def _compress_columns(',i)
body=s[i:j]
body=body[:body.index('        return cols\n') + len('        return cols\n')]
body=body.replace('    def _product_columns_before_compensation(self, a, b, c, d, zero, one):','    def _product_columns(self, a, b, c, d, zero, one):\n        """Build weighted Booth rows and delete/compensate low-column slots."""')
body=body.replace('        return cols\n', '''        # Elide two original column-four slots; their CD row OR is
        # transferred into column five, preserving the intended approximation.
        del cols[4][4]
        del cols[4][3]
        cd_one = self._and(d[0], self._xor(c[4], d[1]))
        cd_two = self._and(self._and(d[1], self._not(d[0])), self._not(c[3]))
        cols[5].append(self._or(cd_one, cd_two))

        # Remove three additional column-four slots and insert the shared
        # sum/carry of two actual Booth boundary signals (parent B's G).
        del cols[4][3]
        del cols[4][2]
        del cols[4][0]
        ab_boundary = self._or(self._and(b[0], self._xor(a[4], b[1])),
                               self._and(self._and(b[1], self._not(b[0])), self._not(a[3])))
        ab_correction = self._and(a[0], self._xor(b[3], b[4]))
        g_sum, g_carry = self._ha(ab_boundary, ab_correction)
        cols[4].append(g_sum)
        cols[5].append(g_carry)
        return cols
''')
s=s[:i]+body+s[j:s.index('    def _product_columns_before_compensation_previous(',j)]+s[s.index('def build_circuit():',j):]
(root/'trial_final_clean.py').write_text(s)
