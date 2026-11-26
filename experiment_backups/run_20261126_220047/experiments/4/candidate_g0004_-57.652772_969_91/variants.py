"""Generate local construction-time gate variants and measure full weighted cost."""
from pathlib import Path
import subprocess
import sys
root = Path('/home/guoliang/multiplier')
dir = root / 'experiments/4/candidate_g0004_0009'
base = (dir / 'trial_a.py').read_text()
variants = {}
variants['no_special_and'] = base[:base.index('    def xor_operands(')] + '\ndef build_circuit():\n    return Candidate()._build_circuit()\n'
variants['native_xor'] = base.replace('        both = self._and(a, b)\n        either = self._or(a, b)\n        return self._and_absorb(either, self._not(both))', '        return super()._xor(a, b)')
variants['native_xor_no_special_and'] = variants['no_special_and'].replace('        both = self._and(a, b)\n        either = self._or(a, b)\n        return self._and_absorb(either, self._not(both))', '        return super()._xor(a, b)')
variants['majority_alt'] = base.replace('                    x0x2 = self._and(x0, x2)\n                    x1_or_x0x2 = self._or(x1, x0x2)\n                    x0_or_x2 = self._or(x0, x2)\n                    carry = self._and(x1_or_x0x2, x0_or_x2)', '                    carry = self._or(self._and(x0, x2), self._and(x1, self._or(x0, x2)))')
variants['no_absorb'] = base.replace('_USE_ABSORPTION = True','_USE_ABSORPTION = False')
variants['native_row_xor'] = base.replace('mk_xor_list.append(self._xor(q[2 * step + 1], self._bit(m, k, zero)))','mk_xor_list.append(super()._xor(q[2 * step + 1], self._bit(m, k, zero)))')
variants['native_selector_xor'] = base.replace('generated_one = self._xor(generated_m, low)', 'generated_one = super()._xor(generated_m, low)').replace('self._xor(h, generated_m)', 'super()._xor(h, generated_m)')
variants['reference_fa'] = base.replace('                if col == 3 and compressor_index <= 1:', '                if False:')
for name, text in variants.items():
    path = dir / ('trial_' + name + '.py')
    path.write_text(text)
    result = subprocess.run([sys.executable, str(root/'gate_cost.py'), str(path)], capture_output=True, text=True)
    print(name, result.stdout.strip(), result.stderr[-400:], flush=True)
