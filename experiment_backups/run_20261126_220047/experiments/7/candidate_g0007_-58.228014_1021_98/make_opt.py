from pathlib import Path
folder=Path('/home/guoliang/multiplier/experiments/7/candidate_g0007_0010')
src=(folder/'trial_b_nomux.py').read_text()
# Local Boolean equivalence: replace exact full-adder sum with expression
# using already-constructed carry half-adder terms; explore native XOR only
# during compression/output, leaving product-stage expression stable.
marker='    def _compress_columns(self):\n'
new='''    def _xor(self, a, b):
        if getattr(self, "_final_stage", False):
            return super()._xor(a, b)
        both = self._and(a, b)
        either = self._or(a, b)
        return self._and(either, self._not(both))

'''
start=src.index('    def _xor(self, a, b):')
end=src.index('    def _one_product_columns',start)
src=src[:start]+new+src[end:]
src=src.replace(marker,marker+'        self._final_stage = True\n')
(folder/'trial_b_xor.py').write_text(src)
# Phase-local optimization: exact compact XOR for output adder only,
# preserves compression ordering and gates.
src2=src.replace('        self._final_stage = True\n','',1).replace('    def _build_outputs(self):\n','    def _build_outputs(self):\n        self._final_stage = True\n')
# Optimize fused architecture, rather than only parent B.
fused=(folder/'trial_fused.py').read_text()
a=fused.index('    def _xor(self, a, b):')
b=fused.index('    def _one_product_columns',a)
fused=fused[:a]+new+fused[b:]
fused=fused.replace(marker,marker+'        self._final_stage = True\n')
(folder/'trial_fused_xor.py').write_text(fused)
