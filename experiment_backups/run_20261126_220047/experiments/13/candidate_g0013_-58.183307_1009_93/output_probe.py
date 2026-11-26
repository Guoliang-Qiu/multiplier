from pathlib import Path
p=Path(__file__).parent
s=(p/'clean_fused.py').read_text()
s=s.replace('''    def _compress_columns(self):
        # Reference LIFO compressor is used unchanged.
        self._compress_columns_reference()''','''    def _compress_columns(self):
        # The approximate low-weight output pass below differs from the
        # reference, but compression itself is the exact reference LIFO pass.
        self._compress_columns_reference()''')
needle='''        # Parent one's exact top-row sharing: factor mutually exclusive sign'''
assert needle in s
s=s.replace('''        pos = self._and(self._not(q_bits[8]), q_bits[7])
        neg = self._and(q_bits[8], self._not(q_bits[7]))
        active = self._or(pos, neg)''','''        pos = self._and(self._not(q_bits[8]), q_bits[7])
        neg = self._and(q_bits[8], self._not(q_bits[7]))
        active = self._or(pos, neg)''')
# no-op difference means do not write variants
