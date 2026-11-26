"""Try exact compressor scheduling and low-column G alternatives."""
from pathlib import Path
folder=Path('/home/guoliang/multiplier/experiments/4/candidate_g0004_0010')
s=(folder/'fused_shared.py').read_text()
for lim in (-1,0,1,2,3):
 t=s.replace('compressor_index <= 1:',f'compressor_index <= {lim}:')
 (folder/f'compress_{lim}.py').write_text(t)
for col in (4,5,6,7,8):
 t=s.replace('if col < 7 else self._xor',f'if col < {col} else self._xor')
 (folder/f'output_{col}.py').write_text(t)
# Retain A-parent merged CD two-output, but use B's deletion/shift for AB.
start=s.index('        # Compatible B-parent correction:')
end=s.index('        return cols',start)
g='''        # Fuse the B-parent AB relocation with A-parent CD local 3:2 G.
        p0, p1, p2 = cols[4][3:6]
        either = self._or(p0, p2)
        carry = self._and(p1, either)
        total = self._gate('XOR', p1, either)
        del cols[4][3:6]
        cols[4].insert(3, total)
        cols[5].append(carry)
        g0 = cols[4][0]
        del cols[4][2]
        del cols[4][0]
        cols[5].append(g0)
'''
(folder/'fused_cd_ab.py').write_text(s[:start]+g+s[end:])
