from pathlib import Path
r=Path('/home/guoliang/multiplier/experiments/11/candidate_g0011_0010')
s=(r/'fusion_step0.py').read_text()
for start,end in ((3,7),(4,9),(5,9),(6,9),(7,9),(3,6)):
 t=s.replace('for k in range(3, 9):\n                old = self._or(self._and(one_digit',f'for k in range({start}, {end}):\n                old = self._or(self._and(one_digit')
 assert t!=s
 (r/f'step0_{start}_{end}.py').write_text(t)
# Exact lower carry cell uses the other parent's term but optimize the
# complete final adder without touching the Booth row construction.
t=s.replace('outputs.append(self._or(bucket[0], carry) if col < 7 else self._xor(bucket[0], carry))','outputs.append(self._or(bucket[0], carry) if col < 7 else super()._xor(bucket[0], carry))')
(r/'native_output_xor.py').write_text(t)
# Boolean majority carry alternative with shared OR-and-AND factorization.
t=s.replace('carry = self._and(x1_or_x0x2, x0_or_x2)','carry = self._or(x0x2, self._and(x1, x0_or_x2))')
(r/'major_factored.py').write_text(t)
