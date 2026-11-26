"""Flatten only staged compensation bookkeeping, not arithmetic stages."""
from pathlib import Path
p=Path('/home/guoliang/multiplier/experiments/3/candidate_g0003_0008')
s=(p/'top_rewrite.py').read_text()
start=s.index('    def _product_columns_before_compensation_previous(')
end=s.index('\ndef build_circuit():',start)
replacement='''    def _product_columns(self, a, b, c, d, zero, one):
        """Build joint Booth columns; remove slots and add weighted corrections.

        Keep the original column order: the approximate compressor's input
        ordering is significant even when every slot carries the same weight.
        """
        columns = self._product_columns_before_compensation(a, b, c, d, zero, one)
        del columns[3][1]
        del columns[3][0]
        # Joint-product correction G = (D1 & (D0 | ~C2)) ^ (D0 & C3).
        g = self._xor(self._and(d[1], self._or(d[0], self._not(c[2]))),
                      self._and(d[0], c[3]))
        columns[4].append(g)
        del columns[4][6]
        columns[4].append(one)
        del columns[4][1]
        del columns[4][0]
        # Retain the early A*B Booth observation at its measured weight.
        two = self._and(b[1], self._not(b[0]))
        early = self._xor(self._or(self._and(b[0], a[4]),
                                   self._and(two, a[3])), b[1])
        columns[5].append(early)
        return columns
'''
s=s[:start]+replacement+s[end:]
s=s.replace('''                # k=2 also shares the sign XOR with k=3.
''','''                # Share the bit-2 sign XOR with neighboring Booth cells.
''')
s=s.replace('''                    val = self._and(self._or(one, negative), self._not(self._xor(low, mk)))''','''                    # Exact top Booth row: active=(one|negative), and the
                    # selected bit equals XNOR(low, mk) when active.
                    val = self._and(self._or(one, negative),
                                    self._not(self._xor(low, mk)))''')
s=s.replace('''                        # At the saturated top cell get_xor(9) == get_xor(8);
                        # factor the common XOR signal and reuse the sign guard.''','''                        # Saturated k=9 reuses the k=8 sign XOR, avoiding a
                        # redundant high-end Boolean cone.''')
(p/'optimized_clean.py').write_text(s)
