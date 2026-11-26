from pathlib import Path
r=Path('/home/guoliang/multiplier/experiments/11/candidate_g0011_0010')
s=(r/'primitive_fused.py').read_text()
# Replace local MUX cell with 4 primitive gates plus XOR3 explicit;
# try cofactored selector when e and a/b selectors overlap.
needle="bucket[i] = self._xor(e0, self._or(self._and(a0, b0), self._and(c0, d0)))"
for name,replacement in {
 'xor_native':"bucket[i] = super()._xor(e0, self._or(self._and(a0, b0), self._and(c0, d0)))",
 'xor_de_morgan':"bucket[i] = self._not(self._xor(e0, self._and(self._not(self._and(a0, b0)), self._not(self._and(c0, d0)))))",
}.items():
 (r/f'cell_{name}.py').write_text(s.replace(needle,replacement))
