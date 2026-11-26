"""Generate local construction-time trials and compare configured-stimulus subset."""
import importlib.util
import json
from pathlib import Path
import numpy as np

root = Path('/home/guoliang/multiplier')
folder = root / 'experiments/2/candidate_g0002_0000/deep_optimization'
original = (root / 'generations/2/candidate_g0002_0000.py').read_text()
old = '''        # X refers to nodes in the original pre-compression prefix.
        g_0 = 119
        g_1 = 110
        g_2 = zero
        g_3 = one
        g_4 = self._gate('OR', g_0, g_1)
        # Match the fixed insertion buffers used by the error table.
        columns[4].append(self.add('OR', g_4, zero))'''
new = '''        # Capture Booth selector signals, not scheduling-dependent gate IDs.
        g_0 = self._and(self._not(self._and(b[3], self._or(b[1], b[2]))),
                        self._or(b[3], self._and(b[1], b[2])))
        g_1 = self._xor(b[1], b[2])
        columns[4].append(self._or(g_0, g_1))'''
assert old in original
base = original.replace(old, new)
factor = '''        # Construction-time common-selector factoring, never post-build.
        if kind in ('OR', 'AND') and len(inputs) == 2 and KIND_FILTER:
            inner = 'AND' if kind == 'OR' else 'OR'
            left, right = (self.nodes[x] for x in inputs)
            if left.kind == inner and right.kind == inner:
                common = set(left.inputs) & set(right.inputs)
                if common:
                    shared = next(iter(common))
                    x = next(i for i in left.inputs if i != shared)
                    y = next(i for i in right.inputs if i != shared)
                    return super()._gate(inner, shared, super()._gate(kind, x, y, absorption=True), absorption=True)
'''
needle = '''    def _gate(self, kind, *inputs, absorption=False):
        return super()._gate(kind, *inputs, absorption=absorption or self._USE_ABSORPTION)'''
assert needle in base
variants = {'semantic':base}
for name, cond in [('factor_or', "kind == 'OR'"), ('factor_and', "kind == 'AND'"), ('factor_both', 'True')]:
    variants[name] = base.replace(needle, needle.replace('        return super()', factor.replace('KIND_FILTER',cond) + '        return super()'))
stim = np.load(root/'stimulus.npy', allow_pickle=False)
inputs = [tuple(map(int, row)) for row in stim[::4096]]
def load(path, name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build_circuit()
reference=load(root/'generations/2/candidate_g0002_0000.py','reference')
raw_ref=reference.simulate_many(inputs)
for name, content in variants.items():
    path=folder/(name+'.py')
    path.write_text(content)
    try:
        circ=load(path,name)
        circ.validate()
        raw=circ.simulate_many(inputs)
        cost=circ.gatecost().total
        mismatch=sum(a!=b for a,b in zip(raw,raw_ref))
        sample=stim[::4096]
        ref=(sample[:,0].astype(float)*sample[:,1]+sample[:,2].astype(float)*sample[:,3])/128
        quant=np.floor(np.array(raw)/128+0.5)
        evm=float(20*np.log10(np.linalg.norm(ref-quant)/np.linalg.norm(ref)))
        print(json.dumps(dict(trial=name,cost=cost,slots=circ.partial_product_count,raw_mismatch=mismatch,subset_evm=evm)),flush=True)
    except Exception as e:
        print(json.dumps(dict(trial=name,error=repr(e))),flush=True)
