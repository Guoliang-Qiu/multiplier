from pathlib import Path
r=Path('/home/guoliang/multiplier/experiments/11/candidate_g0011_0010')
s=(r/'primitive_fused.py').read_text()
# G-output local half-adder factoring and pure Boolean forms; signal indices
# stay stable because correction is generated only after parent rows.
variants={
 'g7_xor': [('g_7, g_9 = self._ha(g_0, g_5)','g_7 = self._xor(g_0, g_5)\n        g_9 = self._and(g_0, g_5)')],
 'g8_or': [('g_8 = self._or(g_6, g_7)','g_8 = self._or(g_6, self._or(g_0, g_5))')],
 'g5_one': [('g_5 = self._gate(\'OR\', g_1, g_2)','g_5 = self._or(g_1, g_2)')],
 'no_absorption': [('_USE_ABSORPTION = True','_USE_ABSORPTION = False')],
}
for name,edits in variants.items():
 t=s
 for old,new in edits:
  assert old in t
  t=t.replace(old,new)
 (r/f'local_{name}.py').write_text(t)
