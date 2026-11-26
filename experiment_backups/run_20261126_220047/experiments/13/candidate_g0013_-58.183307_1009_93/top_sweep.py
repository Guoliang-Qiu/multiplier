from pathlib import Path
p=Path(__file__).parent
base=(p/'parent2_nomux_g.py').read_text()
# Source top-row factor creates replacement cells; per-index exactly preserve original topology.
start=base.index('        # Exact local Booth top-row factorization') if '        # Exact local Booth top-row factorization' in base else -1
assert start<0
needle='''        return columns

    def _product_columns_before_compensation'''
for mask in range(1,128):
 kset=tuple(k for k in range(2,9) if mask & (1<<(k-2)))
 block='''        # Selectively factor exact Booth sign cells; no change in weighted columns.\n        pos = self._and(self._not(q_bits[8]), q_bits[7])\n        neg = self._and(q_bits[8], self._not(q_bits[7]))\n        active = self._or(pos, neg)\n        for k in '''+repr(kset)+''':\n            old = self._or(self._and(pos, m_bits[k]), self._and(neg, self._not(m_bits[k])))\n            new = self._and(active, self._not(self._xor(q_bits[7], m_bits[k])))\n            if k == 8:\n                old, new = self._not(old), self._not(new)\n            assert columns[8+k].count(old) == 1\n            columns[8+k][columns[8+k].index(old)] = new\n        return columns\n\n    def _product_columns_before_compensation'''
 (p/('topmask_'+str(mask)+'.py')).write_text(base.replace(needle,block))
