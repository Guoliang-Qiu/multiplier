from pathlib import Path
folder=Path('/home/guoliang/multiplier/experiments/7/candidate_g0007_0010')
src=(folder/'trial_clean.py').read_text()
# Parent B's localized approx majority compressor is especially inexpensive
# for lower columns; test on A's different Booth layout without assuming
# its accuracy transfers, preserving the semantic compression stage.
block='''                if col == 3 and compressor_index <= 1:
'''
replacement='''                if col in (2, 3, 4) and x0 not in (zero, one) and x1 not in (zero, one) and x2 not in (zero, one):
                    ac = self._and(x0, x2)
                    carry = self._and(self._or(x1, ac), self._or(x0, x2))
                    compressor_index += 1
                    if col + 1 < OUT_TOTAL:
                        all_columns[col + 1].append(carry)
                    continue
                if col == 3 and compressor_index <= 1:
'''
assert block in src
(folder/'trial_majority.py').write_text(src.replace(block,replacement))
# Complementary target approximations: alter sign/compensation independently.
for comp in ['10, 11, 13, 15, 18','10, 11, 13, 15','10, 11, 13, 18','10, 11, 15']:
 name='trial_comp_'+comp.replace(', ','_')
 (folder/(name+'.py')).write_text(src.replace('COMP_COLS = (10, 11, 13, 15)',f'COMP_COLS = ({comp})'))
