from pathlib import Path
p=Path(__file__).parent
for variant in ['parent2_nomux','parent2_nomux_top','parent2_primitive','parent2_primitive_top']:
 s=(p/(variant+'.py')).read_text()
 s=s.replace('''g_0 = self._mux_xor(d[1], d[0], d[1], self._not(c[2]),
                            self._and(d[0], c[3]))''','''g_0 = self._xor(self._and(d[0], c[3]),
                        self._and(d[1], self._or(d[0], self._not(c[2]))))''')
 (p/(variant+'_g.py')).write_text(s)
