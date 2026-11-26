"""Fuse B partial-product deletion with A optimized row/cone architecture."""
from pathlib import Path
p=Path(__file__).resolve().parent
b=(p/'b_expand.py').read_text()
start=b.index('    def _xor(self, a, b):')
end=b.index('    def _one_product_columns(',start)
variants={}
variants['b_native']=b[:start]+b[end:]
# Replace B complete compressor with A's different exact ordering; avoid applying
# A output stage until checking its behavior with B's altered low-bit terms.
a=(p/'a_special0.py').read_text()
start=a.index('    def _compress_columns(self):')
end=a.index('    def _build_outputs(self):',start)
cb=a[start:end]
for name,src in list(variants.items()):
 variants[name+'_comp']=src[:src.index('    def _compress_columns(self):')]+cb+src[src.index('    def _build_outputs(self):'):]
for name,src in variants.items():
 (p/(name+'.py')).write_text(src)
