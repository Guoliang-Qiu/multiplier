"""Generate strictly-four-gate local construction-time variants."""
from pathlib import Path
import itertools

ROOT = Path(__file__).resolve().parents[4]
BASE = (ROOT / 'generations/3/candidate_g0003_-57.898558_992.8_92.py').read_text()
OUT = Path(__file__).resolve().parent
assert BASE.count('self._mux_xor(') == 4
REPL = {
    'a': ('''a = self._mux_xor(one, m_bits[2], two, p,
                                  self._and(one, q_bits[2 * step + 1]))''',
          '''a = self._xor(self._or(self._and(one, m_bits[2]), self._and(two, p)),
                              self._and(one, q_bits[2 * step + 1]))'''),
    'cell': ('''val = self._mux_xor(one, self._bit(m_bits, k, zero),
                                            two, self._bit(m_bits, k - 1, zero), cell_neg)''',
             '''val = self._xor(self._or(self._and(one, self._bit(m_bits, k, zero)),
                                                   self._and(two, self._bit(m_bits, k - 1, zero))), cell_neg)'''),
    'g': ('''g_0 = self._mux_xor(d[1], d[0], d[1], self._not(c[2]),
                            self._and(d[0], c[3]))''',
          '''g_0 = self._xor(self._and(d[1], self._or(d[0], self._not(c[2]))),
                            self._and(d[0], c[3]))'''),
    'early': ('''early = self._mux_xor(b[0], a[4], first, a[3], b[1])''',
              '''early = self._xor(self._or(self._and(b[0], a[4]), self._and(first, a[3])), b[1])'''),
}

def build(cell, adder, ex):
    text = BASE
    for old,new in REPL.values():
        assert text.count(old)==1,old
        text=text.replace(old,new)
    old = REPL['cell'][1]
    if cell == 'shared':
        new = '''val = self._or(self._and(one, get_xor(k)), self._and(two, get_xor(k - 1)))'''
        assert text.count(old)==1
        text=text.replace(old,new)
    elif cell == 'factor':
        new = '''val = self._or(self._and(one, self._xor(self._bit(m_bits, k, zero), negative)),
                                       self._and(two, self._xor(self._bit(m_bits, k - 1, zero), negative)))'''
        assert text.count(old)==1
        text=text.replace(old,new)
    elif cell == 'guard':
        new = '''val = self._xor(self._or(self._and(one, self._bit(m_bits, k, zero)),
                                                   self._and(two, self._bit(m_bits, k - 1, zero))),
                                        self._and(negative, self._or(one, two)))'''
        assert text.count(old)==1
        text=text.replace(old,new)
    if adder in ('xor','majority'):
        carry = ('self._or(self._and(a, b), self._and(ab, cin))' if adder == 'xor' else
                 'self._or(self._and(a, b), self._and(cin, self._or(a, b)))')
        text=text.replace('    def _compress_columns(self):', f'''    def _fa(self, a, b, cin):
        ab = self._xor(a, b)
        return self._xor(ab, cin), {carry}

    def _compress_columns(self):''')
    if ex == 'xnor':
        text=text.replace('    def _one_product_columns(', '''    def _xor(self, a, b):
        both = self._and(a, b)
        either = self._or(a, b)
        return self._and(either, self._not(both))

    def _one_product_columns(''')
    elif ex == 'demorgan':
        text=text.replace('    def _one_product_columns(', '''    def _xor(self, a, b):
        return self._or(self._and(a, self._not(b)), self._and(b, self._not(a)))

    def _one_product_columns(''')
    assert '_mux_xor(' not in text and 'MUX_XOR"' not in text
    return text

for cell,adder,ex in itertools.product(('direct','shared','factor','guard'),('original','xor','majority'),('native','xnor','demorgan')):
    name=f'{cell}_{adder}_{ex}'
    (OUT/f'{name}.py').write_text(build(cell,adder,ex))
