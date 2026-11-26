"""Explore local exact implementations for the fused CD G outputs."""
from pathlib import Path
folder=Path('/home/guoliang/multiplier/experiments/4/candidate_g0004_0010')
s=(folder/'fused_cd_ab.py').read_text()
old='''        carry = self._and(p1, either)
        total = self._gate('XOR', p1, either)'''
variants={
 'g_factored':'''        carry = self._and(p1, either)
        total = self._and(self._or(p1, either), self._not(carry))''',
 'g_or':'''        carry = self._and(p1, either)
        total = self._or(self._and(p1, self._not(either)), self._and(self._not(p1), either))''',
 'g_full':'''        total, carry = self._add3(p0, p1, p2)''',
}
for name,body in variants.items():
 (folder/(name+'.py')).write_text(s.replace(old,body))
