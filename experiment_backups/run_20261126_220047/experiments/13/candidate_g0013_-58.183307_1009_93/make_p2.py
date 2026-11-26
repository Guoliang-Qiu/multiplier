from pathlib import Path
p=Path(__file__).parent
s=Path('/home/guoliang/multiplier/generations/13/candidate_g0013_-58.183307_1010.6_93.py').read_text()
variants={}
variants['parent2_primitive']=s.replace('''    @staticmethod
    def _bit''','''    def _xor(self, a, b):
        both = self._and(a, b)
        either = self._or(a, b)
        return self._and(either, self._not(both))

    @staticmethod
    def _bit''')
variants['parent2_nomux']=variants['parent2_primitive'].replace('''a = self._mux_xor(one, m_bits[2], two, p,
                                  self._and(one, q_bits[2 * step + 1]))''','''a = self._or(self._and(one, get_xor(2)), self._and(two, p))''').replace('''val = self._mux_xor(one, self._bit(m_bits, k, zero),
                                            two, self._bit(m_bits, k - 1, zero), cell_neg)''','''val = self._or(self._and(one, get_xor(k)), self._and(two, get_xor(k - 1)))''')
# parent one's top-row identity is a safe exact substitution for the original top row; targeted at step 4.
for name in ('parent2_primitive','parent2_nomux'):
 x=variants[name]
 needle='''        return columns

    def _product_columns_before_compensation'''
 patch='''        # Exact local Booth top-row factorization, retaining the cell signs.
        pos = self._and(self._not(q_bits[8]), q_bits[7])
        neg = self._and(q_bits[8], self._not(q_bits[7]))
        active = self._or(pos, neg)
        for k in range(2, 9):
            old = self._or(self._and(pos, m_bits[k]),
                           self._and(neg, self._not(m_bits[k])))
            new = self._and(active, self._not(self._xor(q_bits[7], m_bits[k])))
            if k == 8:
                old, new = self._not(old), self._not(new)
            assert columns[8 + k].count(old) == 1
            columns[8 + k][columns[8 + k].index(old)] = new
        return columns

    def _product_columns_before_compensation'''
 variants[name+'_top']=x.replace(needle,patch)
for name,text in variants.items(): (p/(name+'.py')).write_text(text)
