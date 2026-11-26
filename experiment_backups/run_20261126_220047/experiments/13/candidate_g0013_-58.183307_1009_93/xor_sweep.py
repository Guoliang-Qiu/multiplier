from pathlib import Path
p=Path(__file__).parent
s=(p/'parent2_nomux_top_g.py').read_text()
old='''        both = self._and(a, b)
        either = self._or(a, b)
        return self._and(either, self._not(both))'''
assert old in s
variants={
 'xor_de_morgan':'''        return self._and(self._or(a,b), self._or(self._not(a), self._not(b)))''',
 'xor_disjoint':'''        return self._or(self._and(a,self._not(b)),self._and(b,self._not(a)))''',
 'xor_nand':'''        return self._not(self._or(self._and(a,b),self._and(self._not(a),self._not(b))))''',
 'xor_library':'''        return self._gate("XOR",a,b)''',
}
for name,body in variants.items(): (p/(name+'.py')).write_text(s.replace(old,body))
