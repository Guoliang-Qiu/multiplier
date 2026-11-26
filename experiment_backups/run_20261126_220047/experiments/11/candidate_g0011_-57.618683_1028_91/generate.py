from pathlib import Path
root=Path(__file__).resolve().parent
base=(root/'trial0.py').read_text()
# Parent B's OR-based low-bit carry, retaining parent A's FIFO compressor and column layout.
needle='''            elif len(bucket) == 1:
                total, carry = self._ha(bucket[0], carry)
                outputs.append(total)
'''
replacement='''            elif len(bucket) == 1:
                if col <= 6:
                    outputs.append(self._or(bucket[0], carry))
                    carry = self._and(bucket[0], carry)
                else:
                    total, carry = self._ha(bucket[0], carry)
                    outputs.append(total)
'''
assert needle in base
(root/'trial1.py').write_text(base.replace(needle,replacement))
# Parent B's LIFO compressor, retaining parent A's compensation layout.
start=base.index('    def _compress_columns(self):')
end=base.index('    def _build_outputs(self):',start)
lifo='''    def _compress_columns(self):
        # Parent B's reference LIFO compression order; placement is unchanged.
        self._compress_columns_reference()

'''
(root/'trial2.py').write_text(base[:start]+lifo+base[end:])
(root/'trial3.py').write_text((base[:start]+lifo+base[end:]).replace(needle,replacement))
