"""Refactor parent-B compensation into stable, locally constructed Booth terms."""
from pathlib import Path
root=Path('/home/guoliang/multiplier/experiments/4/candidate_g0004_0009')
s=(root/'trial_b_only_col4.py').read_text()
# Make shared high-bit XORs while constructing partial products, not as a late graph substitution.
i=s.index('                    if step in (1, 2) and 3 <= k <= 8 and k < q_bits_of_step - 1:')
j=s.index('                if k == q_bits_of_step - 1:',i)
s=s[:i]+'''                    # Exact Booth row: selector guards are mutually exclusive.
                    # Reuse the shared row XOR terms (AND/OR only).
                    val = self._or(self._and(generated_one, get_xor(k)),
                                   self._and(two, get_xor(k - 1)))
'''+s[j:]
i=s.index('        # Simplify the existing MUX_XOR correction of Booth digits 1/2.')
j=s.index('        return columns',i)
s=s[:i]+s[j:]
s=s.replace('        g_0 = 414\n        g_1 = 415','''        # CD digit-zero row at weight 5, factored into its disjoint Booth terms.
        g_0 = self._and(d[0], self._xor(c[4], d[1]))
        g_1 = self._and(self._and(d[1], self._not(d[0])),
                        self._xor(c[3], d[1]))''')
s=s.replace('        g_0 = 689\n        g_1 = 230','''        # AB digit-zero boundary and AB digit-one low correction.
        g_0 = self._or(self._and(b[0], self._xor(a[4], b[1])),
                       self._and(self._and(b[1], self._not(b[0])), self._not(a[3])))
        g_1 = self._and(a[0], self._xor(b[3], b[4]))''')
s=s.replace("self.add('OR', g_6, zero)", 'g_6').replace("self.add('OR', g_5, zero)", 'g_5')
s=s.replace('        # X refers to nodes in the original pre-compression prefix.\n','')
# Keep selected compressor and output stages; only delete inaccessible, now obsolete MUX cells.
(root/'trial_structural.py').write_text(s)
