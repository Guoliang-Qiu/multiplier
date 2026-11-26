"""Enumerate exactly equivalent bounded majority carry decompositions."""
from pathlib import Path
import subprocess,json
root=Path('/home/guoliang/multiplier')
folder=root/'experiments/4/candidate_g0004_0007/deep_optimization'
base=(root/'experiments/4/candidate_g0004_0007/parent.py').read_text()
old='''                    x0x2 = self._and(x0, x2)
                    x1_or_x0x2 = self._or(x1, x0x2)
                    x0_or_x2 = self._or(x0, x2)
                    carry = self._and(x1_or_x0x2, x0_or_x2)'''
assert base.count(old)==1
variants={}
for special,pair in [('x0',('x1','x2')),('x1',('x0','x2')),('x2',('x0','x1'))]:
    x,y=pair
    variants[f'pos_{special}']=f'carry = self._and(self._or({special}, self._and({x}, {y})), self._or({x}, {y}))'
    variants[f'sop_{special}']=f'carry = self._or(self._and({x}, {y}), self._and({special}, self._or({x}, {y})))'
    variants[f'pair_{special}']=f'carry = self._or(self._and({x}, {y}), self._or(self._and({special}, {x}), self._and({special}, {y})))'
for name,replacement in variants.items():
    path=folder/f'maj_{name}.py'
    path.write_text(base.replace(old, '                    # Exact three-input majority; local compressor carry only.\n                    '+replacement))
    result=subprocess.run(['python','gate_cost.py',str(path)],cwd=root,text=True,capture_output=True,check=True)
    print(name,json.loads(result.stdout)['gate_cost'],flush=True)
