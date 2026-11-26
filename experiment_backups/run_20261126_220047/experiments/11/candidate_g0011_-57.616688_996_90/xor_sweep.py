from pathlib import Path
r=Path('/home/guoliang/multiplier/experiments/11/candidate_g0011_0010')
s=(r/'primitive_fused.py').read_text()
# Test whether Booth partial-product MUX expansions optimize better with the
# library's native XOR rather than 4-primitive sum-of-products XOR.
for location in ('all','row','compress','output'):
 t=s
 if location=='all':
  t=t.replace('return self._and_absorb(either, self._not(both))','return self._gate("XOR", a, b)')
  # Fixed numerical observations of the original constructed nodes require
  # keeping the parent gate shape during partial-product construction.
  continue
 if location=='row':
  t=t.replace('bucket[i] = self._xor(e0, self._or(self._and(a0, b0), self._and(c0, d0)))','bucket[i] = super()._xor(e0, self._or(self._and(a0, b0), self._and(c0, d0)))')
 if location=='compress':
  t=t.replace('total = self._xor(b_or_ac, a_or_c)','total = super()._xor(b_or_ac, a_or_c)')
 if location=='output':
  t=t.replace('if col < 7 else self._xor(bucket[0], carry)','if col < 7 else super()._xor(bucket[0], carry)')
 (r/f'xor_{location}.py').write_text(t)
