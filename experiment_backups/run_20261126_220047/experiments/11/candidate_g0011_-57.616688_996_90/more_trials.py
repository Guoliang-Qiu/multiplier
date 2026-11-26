from pathlib import Path
root=Path('/home/guoliang/multiplier/experiments/11/candidate_g0011_0010')
s=(root/'fusion_step0.py').read_text()
variants={
 'carry_or8': [('col < 7 else','col < 8 else')],
 'carry_or6': [('col < 7 else','col < 6 else')],
 'major_more': [('MAJ_COLS = (0, 1, 2, 3)','MAJ_COLS = (0, 1, 2, 3, 4, 5)')],
 'major_less': [('MAJ_COLS = (0, 1, 2, 3)','MAJ_COLS = (0, 1, 2)')],
 'comp18_off': [('COMP_COLS = (10, 11, 13, 15, 18)','COMP_COLS = (10, 11, 13, 15)')],
 'out_ha': [('total, carry = self._add3(bucket[0], bucket[1], carry)','total, carry = self._add3(bucket[0], bucket[1], carry)')],
 'xor_final': [('outputs.append(self._or(bucket[0], carry) if col < 7 else self._xor(bucket[0], carry))','outputs.append(self._xor(bucket[0], carry))')],
}
for name,edits in variants.items():
 if name=='out_ha':continue
 t=s
 for a,b in edits:
  assert a in t
  t=t.replace(a,b)
 (root/(name+'.py')).write_text(t)
