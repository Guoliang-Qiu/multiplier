from pathlib import Path
r=Path('/home/guoliang/multiplier/experiments/11/candidate_g0011_0010')
s=(r/'primitive_fused.py').read_text()
# Parent special AND identity uses four-input Booth-selector matching; check
# effect of enabling it only in row generation versus downstream adders.
t=s.replace("    def _and(self, a, b):\n        for n, x", "    def _and(self, a, b):\n        if getattr(self, '_plain_and', False):\n            return super()._and(a, b)\n        for n, x")
for where,needle in [('compression','    def _compress_columns(self):'),('outputs','    def _build_outputs(self):')]:
 if where=='compression':
  t2=t.replace(needle,'    def _compress_columns(self):\n        self._plain_and = True')
 else:
  t2=t.replace(needle,'    def _build_outputs(self):\n        self._plain_and = True')
 (r/f'plain_{where}.py').write_text(t2)
