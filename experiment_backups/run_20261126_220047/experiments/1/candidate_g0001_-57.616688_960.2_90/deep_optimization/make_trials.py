"""Create local trials without changing the delivery candidate."""
from pathlib import Path
base = Path('/home/guoliang/multiplier/experiments/1/candidate_g0001_0001/parent.py').read_text()
out = Path('/home/guoliang/multiplier/experiments/1/candidate_g0001_0001/deep_optimization')
out.mkdir(parents=True, exist_ok=True)
old = '''        # Simplify the existing MUX_XOR correction of Booth digits 1/2.\n'''
new = '''        # Constant-fold the three correction insertion buffers locally after\n        # the original observations have been captured. Their source signals\n        # remain in their original weighted columns.\n        for col in (4, 5, 6):\n            for ix, signal in enumerate(columns[col]):\n                node = self.nodes[signal]\n                if node.kind == 'OR' and zero in node.inputs:\n                    columns[col][ix] = node.inputs[0] if node.inputs[1] == zero else node.inputs[1]\n        # Simplify the existing MUX_XOR correction of Booth digits 1/2.\n'''
assert base.count(old) == 1
replacements = {
    "columns[5].append(self.add('OR', g_6, zero))": "columns[5].append(self._or(g_6, zero))",
    "columns[4].append(self.add('OR', g_5, zero))": "columns[4].append(self._or(g_5, zero))",
    "columns[5].append(self.add('OR', g_8, zero))": "columns[5].append(self._or(g_8, zero))",
    "columns[6].append(self.add('OR', g_9, zero))": "columns[6].append(self._or(g_9, zero))",
}
for previous, replacement in replacements.items():
    assert base.count(previous) == (2 if "g_6, zero" in previous else 1)
    base = base.replace(previous, replacement)
(out / 'direct_fold.py').write_text(base)
