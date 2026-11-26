"""Screen structural optimized candidate local gate transformations."""
from pathlib import Path
import subprocess,sys
root=Path('/home/guoliang/multiplier'); directory=root/'experiments/4/candidate_g0004_0009'
base=(directory/'trial_structural.py').read_text()
variants={
 'no_special_and':base[:base.index('    def xor_operands(')]+base[base.index('    def _product_columns_before_compensation_previous('):],
 'simple_ha':base.replace('g_5, g_6 = self._ha(g_0, g_1)','g_5 = self._xor(g_0, g_1)\n        g_6 = self._and(g_0, g_1)'),
 'simple_ha_native_xor':base.replace('g_5, g_6 = self._ha(g_0, g_1)','g_5 = super()._xor(g_0, g_1)\n        g_6 = self._and(g_0, g_1)'),
 'alt_first_or':base.replace("g_6 = self._gate('OR', g_0, g_1)","g_6 = self._xor(g_0, g_1)"),
 'compact_first':base.replace('g_0 = self._and(d[0], self._xor(c[4], d[1]))\n        g_1 = self._and(self._and(d[1], self._not(d[0])),\n                        self._xor(c[3], d[1]))','g_0 = self._and(d[0], self._xor(c[4], d[1]))\n        g_1 = self._and(self._and(d[1], self._not(d[0])), self._not(c[3]))'),
}
for name,text in variants.items():
 path=directory/f'trial_opt_{name}.py';path.write_text(text)
 p=subprocess.run([sys.executable,str(root/'gate_cost.py'),str(path)],capture_output=True,text=True)
 print(name,p.stdout.strip(),p.stderr[-300:],flush=True)
