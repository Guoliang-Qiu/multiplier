from pathlib import Path
src=Path('/home/guoliang/multiplier/generations/7/candidate_g0007_-57.841586_960.2_92.py').read_text()
folder=Path('/home/guoliang/multiplier/experiments/7/candidate_g0007_0010')
start=src.index('                    if step in (1, 2) and 3 <= k <= 8')
end=src.index('                if k == q_bits_of_step - 1:',start)
replacement='                    val = self._or(self._and(generated_one, get_xor(k)), self._and(two, get_xor(k - 1)))\n'
src=src[:start]+replacement+src[end:]
(folder/'trial_b_nomux.py').write_text(src)
