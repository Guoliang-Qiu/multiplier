"""Try only correction-constant placement relative to compressed product terms."""
from pathlib import Path
r=Path('/home/guoliang/multiplier/experiments/2/candidate_g0002_0002/deep_optimization');s=(r/'both_carry_zero'/'candidate.py').read_text()
old='''        for col in self.COMP_COLS + self.ROUND_COLS:
            all_columns[col].append(one)'''
assert s.count(old)==1
for col in (10,11,13,15):
 for index in (0,1):
  new=f'''        for col in self.COMP_COLS + self.ROUND_COLS:
            if col == {col}:
                # Same weighted correction constant, inserted into an earlier
                # local 3:2 cone to expose constant-aware compression.
                all_columns[col].insert({index}, one)
            else:
                all_columns[col].append(one)'''
  d=r/f'constant_{col}_{index}';d.mkdir(exist_ok=True);(d/'candidate.py').write_text(s.replace(old,new))
