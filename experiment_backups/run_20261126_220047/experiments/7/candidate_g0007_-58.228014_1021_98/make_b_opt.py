from pathlib import Path
folder=Path('/home/guoliang/multiplier/experiments/7/candidate_g0007_0010')
src=(folder/'trial_b_nomux.py').read_text()
start=src.index('    def xor_operands(')
end=src.index('    def _product_columns(',start)
(folder/'trial_b_simple.py').write_text(src[:start]+src[end:])
# Gate-level experiment: skip custom full-adder, invoke existing tap2's
# constant-aware compressor via same algorithm, but compare parent layout.
src2=src.replace('    MAJ_COLS = (0, 1, 2, 3)', '    MAJ_COLS = ()')
(folder/'trial_b_exactlow.py').write_text(src2)
