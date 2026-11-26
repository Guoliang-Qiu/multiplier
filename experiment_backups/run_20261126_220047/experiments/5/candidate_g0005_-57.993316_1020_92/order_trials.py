"""Cost-screen construction-time compressor ordering; no graph rewriting."""
from pathlib import Path
p=Path(__file__).resolve().parent
src=(p/'a_special0_cheap.py').read_text()
start=src.index('    def _compress_columns(self):')
end=src.index('    def _build_outputs(self):',start)
for order in ('first','last','middle','alternating'):
 for placement in ('append','prepend'):
  for carried in ('append','prepend'):
   text='''    def _compress_columns(self):
        # Exact three-to-two compression; ordering controls local cache reuse.
        for col in range(19):
            bucket = self._columns[col]
            step = 0
            while len(bucket) >= 3:
                ORDER
                total, carry = self._add3(x, y, z)
                PLACE
                if col < 18:
                    CARRY
                step += 1

'''
   choice={'first':'x, y, z = bucket.pop(0), bucket.pop(0), bucket.pop(0)', 'last':'x, y, z = bucket.pop(), bucket.pop(), bucket.pop()', 'middle':'mid = len(bucket) // 2\n                x, y, z = (bucket.pop(mid - 1), bucket.pop(mid - 1), bucket.pop(mid - 1))', 'alternating':'first = step % 2 == 0\n                x, y, z = ((bucket.pop(0), bucket.pop(0), bucket.pop(0)) if first else (bucket.pop(), bucket.pop(), bucket.pop()))'}[order]
   text=text.replace('ORDER',choice).replace('PLACE','bucket.'+ ('append' if placement=='append' else 'insert(0,')+'(total)' if placement=='append' else 'bucket.insert(0, total)')
   text=text.replace('CARRY', 'self._columns[col + 1].append(carry)' if carried=='append' else 'self._columns[col + 1].insert(0, carry)')
   name=f'order_{order}_{placement}_{carried}'
   (p/(name+'.py')).write_text(src[:start]+text+src[end:])
