"""Generate local gate factoring and Booth-sharing experiments."""
from pathlib import Path
p=Path('/home/guoliang/multiplier/experiments/3/candidate_g0003_0008')
s=(p/'primitive_base.py').read_text()
marker='    @staticmethod\n    def _bit'
variants={}
variants['absorb']=s.replace(marker,'''    def _gate(self, kind, *inputs, absorption=False):
        # Parent-two local absorption while gates are constructed; never rewrite a finished graph.
        return super()._gate(kind, *inputs, absorption=absorption or kind in ('AND', 'OR'))

'''+marker)
variants['xor_sop']=s.replace(marker,'''    def _xor(self, a, b):
        # Parent-two sharing-oriented XOR realization.
        both = self._and(a, b)
        either = self._or(a, b)
        return self._and_absorb(either, self._not(both))

'''+marker)
variants['both']=variants['absorb'].replace(marker,'''    def _xor(self, a, b):
        # Parent-two sharing-oriented XOR realization.
        both = self._and(a, b)
        either = self._or(a, b)
        return self._and_absorb(either, self._not(both))

'''+marker)
# Reuse the shared sign correction expression from second parent: h & ~(mid & low).
needle='cell_neg = negative if step == 0 else self._and(negative, self._or(one, two))'
replacement='cell_neg = negative if step == 0 else self._and(negative, self._not(self._and(m, low)))'
for k in ('absorb','xor_sop','both'):
    variants[k+'_correction']=variants[k].replace(needle,replacement)
variants['correction']=s.replace(needle,replacement)
for k,v in variants.items():
    (p/('fusion_'+k+'.py')).write_text(v)
    print(k)
