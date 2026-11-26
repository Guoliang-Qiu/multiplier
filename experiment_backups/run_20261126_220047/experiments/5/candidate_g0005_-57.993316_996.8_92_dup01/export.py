"""Export search finalist as independent readable candidate source."""
import json
from pathlib import Path
here=Path('/home/guoliang/multiplier/experiments/5/candidate_g0005_0003')
choice=json.loads((here/'search_manifest.json').read_text())['best']
if choice is None:raise RuntimeError('no finalist')
source=(here/'parent.py').read_text()
head=source[:source.index('    def _product_columns(self, a, b, c, d, zero, one):')]
head=head.replace('class Candidate(MultiplierCircuit):','DELETIONS = '+repr(tuple(map(tuple,choice['deletions'])))+'\nCORRECTIONS = '+repr(tuple((c,k,tuple(a)) for c,k,a in choice['corrections']))+'\n\nclass Candidate(MultiplierCircuit):')
replacement='''    def _product_columns(self, a, b, c, d, zero, one):
        """Delete original parent slots in reverse order; add local bits.

        Parent approximation is preserved exactly before indexed mutations;
        original compressor and output assembly are inherited unchanged.
        """
        columns = self._product_columns_before_compensation(a, b, c, d, zero, one)
        del columns[3][1]
        del columns[3][0]
        columns[4].append(self._mux_xor(d[1], d[0], d[1],
                                        self._not(c[2]), self._and(d[0], c[3])))
        del columns[4][6]
        columns[4].append(one)
        del columns[4][1]
        columns[4].append(zero)
        del columns[4][6]
        for col, position in sorted(DELETIONS, reverse=True):
            del columns[col][position]
        for col, kind, args in CORRECTIONS:
            if kind == 'one':
                node = one
            elif kind == 'retained':
                node = columns[args[0]][args[1]]
            elif kind == 'input':
                node = (a, b, c, d)[args[0]][args[1]]
            else:
                raise ValueError(kind)
            columns[col].append(node)
        return columns

def build_circuit():
    return Candidate()._build_circuit()
'''
path=here/'finalist.py';path.write_text(head+replacement)
print(path)
