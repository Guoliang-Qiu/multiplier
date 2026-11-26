"""Try sharing outputs of the CD G and final adders by construction."""
from pathlib import Path
folder=Path('/home/guoliang/multiplier/experiments/4/candidate_g0004_0010')
s=(folder/'g_factored.py').read_text()
# Distinct equal-width correction is naturally one less column slot if the AB
# relocated G is used to generate CD's local carry; do not change semantics.
# Optimize output adder's OR-only approximation where OR dominates XOR.
old='''                outputs.append(self._or(bucket[0], carry) if col < 7 else self._xor(bucket[0], carry))
                carry = self._and(bucket[0], carry)'''
assert old in s
# For exact XOR, explicitly share carry AND with OR-XOR identity.
new='''                carry_next = self._and(bucket[0], carry)
                outputs.append(self._or(bucket[0], carry) if col < 7 else self._and(self._or(bucket[0], carry), self._not(carry_next)))
                carry = carry_next'''
(folder/'g_outputshare.py').write_text(s.replace(old,new))
# Only apply exact-shared XOR at high columns; low columns retain OR.
# Optimize majorities with factorized SOP exactly: no output behavior change.
old2='''                    x1_or_x0x2 = self._or(x1, x0x2)
                    x0_or_x2 = self._or(x0, x2)
                    carry = self._and(x1_or_x0x2, x0_or_x2)'''
new2='''                    x0_or_x2 = self._or(x0, x2)
                    carry = self._or(x0x2, self._and(x1, x0_or_x2))'''
(folder/'g_majority.py').write_text(s.replace(old2,new2))
