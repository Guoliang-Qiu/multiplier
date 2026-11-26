"""Deep full-adder local Boolean rewrites with supported gates."""
from pathlib import Path
p=Path(__file__).resolve().parent
src=(p/'a_special0_cheap.py').read_text()
old='    def _one_product_columns'
variants={
'xorprop':'''    def _fa(self, a, b, cin):
        # Share an XOR propagate between parity and the carry's disjoint terms;
        # two AND/OR gates per XOR instead of the tap2 seven-gate FA.
        propagate = self._xor(a, b)
        total = self._xor(propagate, cin)
        carry = self._or(self._and(a, b), self._and(propagate, cin))
        return total, carry

''',
'majprop':'''    def _fa(self, a, b, cin):
        # Parity shares the XOR propagate; carry uses direct majority factoring.
        propagate = self._xor(a, b)
        total = self._xor(propagate, cin)
        carry = self._or(self._and(a, b), self._and(self._or(a, b), cin))
        return total, carry

''',
'xnorprop':'''    def _fa(self, a, b, cin):
        # Complemented propagate drives both carry and parity with free NOT.
        generate = self._and(a, b)
        propagate = self._and(self._or(a, b), self._not(generate))
        total = self._xor(propagate, cin)
        carry = self._or(generate, self._and(propagate, cin))
        return total, carry

'''
}
for name, method in variants.items():
 (p/(f'fa_{name}.py')).write_text(src.replace(old,method+old,1))
