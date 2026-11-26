from pathlib import Path
r=Path('/home/guoliang/multiplier/experiments/11/candidate_g0011_0010')
s=(r/'primitive_fused.py').read_text()
# Observe final pre-compression columns; delete one genuine residual low-weight
# partial-product, independently checking full accuracy afterwards.
for col in (4,5,6,7,8,9,10):
 for ix in range(2 if col==4 else 5):
  t=s.replace('        # Local cell expansion at the row boundary:',f'        if len(columns[{col}]) > {ix}:\n            del columns[{col}][{ix}]\n        # Local cell expansion at the row boundary:')
  assert t!=s
  (r/f'drop_{col}_{ix}.py').write_text(t)
