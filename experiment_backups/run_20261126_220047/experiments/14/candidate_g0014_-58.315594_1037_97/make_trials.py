"""Generate construction-time Booth/low-column fusion experiments from the two read-only parents."""
from pathlib import Path
root = Path('/home/guoliang/multiplier')
base = (root/'generations/14/candidate_g0014_-58.286089_1020_98.py').read_text()
out = root/'experiments/14/candidate_g0014_0010'
def put(name, src):
    (out/(name+'.py')).write_text(src)
assert base.count('        # Delete two original column-three slots, rightmost first.') == 1
fused = base.replace('        # Delete two original column-three slots, rightmost first.',
    '        # Parent two: remove weight-two zero placeholders, preserving correction.\n'
    '        for position in (2, 0):\n'
    '            del all_columns[2][position]\n'
    '        # Parent one: retain low weight-three row deletion.\n'
    '        # Delete two original column-three slots, rightmost first.')
put('fused', fused)
old = 'lower = self._not(m[2]) if step == 0 and k == 3 else get_xor(k - 1)'
assert fused.count(old) == 1
factored = fused.replace(old, 'lower = self._not(m[k - 1]) if step == 0 else get_xor(k - 1)')
put('factored', factored)
put('parent_factored', base.replace(old, 'lower = self._not(m[k - 1]) if step == 0 else get_xor(k - 1)'))
put('factored_onecomp', factored.replace('compressor_index <= 1:', 'compressor_index == 0:'))
put('factored_exactcomp', factored.replace('if col == 3 and compressor_index <= 1:', 'if False:'))
for name in ('fused','factored','parent_factored','factored_onecomp','factored_exactcomp'):
    print(out/(name+'.py'))
