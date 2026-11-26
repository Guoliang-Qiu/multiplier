from pathlib import Path
p=Path(__file__).parent
s=(p/'parent2_nomux_top_g.py').read_text()
anchor='''    @staticmethod
    def _bit'''
forms={
 'fa_xor':'''    def _fa(self, a, b, cin):
        # Exact local compressor with shared parity and carry select.
        parity = self._xor(a, b)
        return self._xor(parity, cin), self._or(self._and(a, b), self._and(parity, cin))

''',
 'fa_maj':'''    def _fa(self, a, b, cin):
        # Exact local majority and parity using a shared pair-AND.
        ab = self._and(a, b)
        t = self._xor(a, b)
        return self._xor(t, cin), self._or(ab, self._and(cin, self._or(a, b)))

''',
 'fa_carry_alt':'''    def _fa(self, a, b, cin):
        # Exact majority carry and XOR parity, testing fanout sharing.
        t = self._xor(a, b)
        return self._xor(t, cin), self._or(self._and(a, cin), self._and(b, self._or(a, cin)))

''',
 'ha_xor':'''    def _ha(self, a, b):
        # Exact local half adder with primitive XOR instead of kit XNOR form.
        return self._xor(a, b), self._and(a, b)

''',
}
for name,method in forms.items(): (p/(name+'.py')).write_text(s.replace(anchor,method+anchor))
