"""Evaluate exact top-row fusion with selected XOR realizations."""
from pathlib import Path
p=Path('/home/guoliang/multiplier/experiments/3/candidate_g0003_0008')
s=(p/'top_rewrite.py').read_text()
needle='    @staticmethod\n    def _bit'
assert needle in s
s=s.replace(needle,'''    def _xor(self, a, b):
        # Share the AND/OR terms of a XOR b with adjacent local Booth cones.
        both = self._and(a, b)
        either = self._or(a, b)
        return self._and_absorb(either, self._not(both))

'''+needle)
(p/'top_xorsop.py').write_text(s)
# Parent-two top-row expression uses the active q[7] digit and XNOR.
# The NOT of XOR is free, and repeated step-four digit signals share upstream gates.
