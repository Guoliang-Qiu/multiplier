"""Trial targeted compensation, carry and Booth-column mutations, keeping stage boundaries."""
from pathlib import Path
root=Path('/home/guoliang/multiplier')
src=(root/'generations/14/candidate_g0014_-58.286089_1020_98.py').read_text()
out=root/'experiments/14/candidate_g0014_0010'
for shift in (-1,1):
    for index in range(4):
        cols=[10,11,13,15]
        cols[index]+=shift
        name=f'comp{index}_{"up" if shift>0 else "down"}'
        (out/(name+'.py')).write_text(src.replace('COMP_COLS = (10, 11, 13, 15)',f'COMP_COLS = {tuple(cols)}'))
for col in (10,11,13,15):
    (out/(f'without{col}.py')).write_text(src.replace('COMP_COLS = (10, 11, 13, 15)',f'COMP_COLS = {tuple(x for x in (10,11,13,15) if x!=col)}'))
for col in (2,3,4,5,6,7,8,9):
    name=f'round{col}'
    (out/(name+'.py')).write_text(src.replace('ROUND_COLS: tuple[int, ...] = ()',f'ROUND_COLS: tuple[int, ...] = ({col},)'))
# Product and output structural optimizations trial: final-adder sum for two
# operands can be cheaper OR when one is provably masked by its other operand;
# do not alter behavior without exhaustive local proof.
