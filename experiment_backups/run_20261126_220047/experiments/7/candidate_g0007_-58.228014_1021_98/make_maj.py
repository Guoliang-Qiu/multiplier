from pathlib import Path
folder=Path('/home/guoliang/multiplier/experiments/7/candidate_g0007_0010')
src=(folder/'trial_majority.py').read_text()
for cols in ['(3,)', '(4,)', '(5,)', '(3, 5)', '(6,)', '(7,)']:
 name='trial_maj_'+cols.strip('()').replace(',','').replace(' ','_')
 text=src.replace('col in (2, 3, 4)',f'col in {cols}')
 (folder/(name+'.py')).write_text(text)
