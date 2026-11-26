from pathlib import Path
folder=Path('/home/guoliang/multiplier/experiments/7/candidate_g0007_0010')
src=(folder/'trial_b_nomux.py').read_text()
start=src.index('    def _gate(self, kind, *inputs, absorption=False):')
end=src.index('    @staticmethod',start)
(folder/'trial_b_nofactor.py').write_text(src[:start]+src[end:])
src2=src.replace('    _USE_ABSORPTION = True','    _USE_ABSORPTION = False')
(folder/'trial_b_noabsorb.py').write_text(src2)
# Parent A's approximate col-3 compressor copied precisely into B's
# compression stage; compare effect of restricting approximation order.
src3=src.replace('    MAJ_COLS = (0, 1, 2, 3)','    MAJ_COLS = (0, 1, 2)')
(folder/'trial_b_maj3.py').write_text(src3)
# Experiment with native XOR on the single high-row equality expression
# (cost of primitive vs 3 gates) requires preserve all surrounding rows.
src4=src.replace('self._and(active, self._not(self._xor(q[7], m[k])))','self._and(active, self._not(super()._xor(q[7], m[k])))')
(folder/'trial_b_nativehi.py').write_text(src4)
