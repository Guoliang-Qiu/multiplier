"""Remove column-4 dead bits without any replacement global rewrite."""
from pathlib import Path
p=Path(__file__).resolve().parent
src=(p/'a_special0.py').read_text()
start=src.index('        columns[4].append(self._xor(')
end=src.index('        return columns',start)
variants={
 'prune_g':'''        # The G insertion in the masked low output cone is unnecessary.
        del columns[4][6]
        columns[4].append(one)
        del columns[4][1]
        return columns
''',
 'prune_zero':'''        columns[4].append(self._xor(self._and(d[1], self._or(d[0], self._not(c[2]))),
                                  self._and(d[0], c[3])))
        del columns[4][6]
        columns[4].append(one)
        del columns[4][1]
        return columns
''',
 'prune_both':'''        del columns[4][6]
        columns[4].append(one)
        del columns[4][1]
        return columns
''',
}
for name, region in variants.items():
 (p/(name+'.py')).write_text(src[:start]+region+src[end+len('        return columns\n'):])
