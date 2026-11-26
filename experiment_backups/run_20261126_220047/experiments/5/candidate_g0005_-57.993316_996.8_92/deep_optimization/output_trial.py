"""One-column exact majority carry factoring for the masked output bit."""
from pathlib import Path
source = Path('/home/guoliang/multiplier/experiments/5/candidate_g0005_0007/parent.py').read_text()
old='''                xy = self._and(x, y)
                carry = self._and(self._or(x, y), self._or(carry, xy))'''
new='''                # Majority(x,y,carry) = xy | ((x|y)&carry).
                # Only carry survives the masked bit-five output; factor it
                # locally without constructing the unused sum node.
                xy = self._and(x, y)
                carry = self._or(xy, self._and(self._or(x, y), carry))'''
assert source.count(old)==1
Path('/home/guoliang/multiplier/experiments/5/candidate_g0005_0007/deep_optimization/output_majority.py').write_text(source.replace(old,new))
