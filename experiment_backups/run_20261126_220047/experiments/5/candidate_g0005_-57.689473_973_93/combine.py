"""Combine previously measured low-weight G substitutions and local factorization."""
from pathlib import Path
import importlib.util
p=Path(__file__).parent
src=(p/'remove_cd4.py').read_text()
a='cols[4][1] = self._or(selected, two)'
assert src.count(a)==1
mods={
'cd_ab4':(a,'cols[4][1] = selected'),
'cd_no_extra':('EXTRA_ONE = {4: 1}','EXTRA_ONE = {}'),
'cd_both':(a,'cols[4][1] = selected'),
'cd_native_xor':('    def _xor(self, a, b):\n        # Preserve the exact XOR identity while exposing the shared absorption\n        # context to tap2\'s gate cache.  The same boundary XOR is consumed by\n        # Booth selectors and compressors, so this avoids a duplicated cone.\n        both = self._and(a, b)\n        either = self._or(a, b)\n        return self._and_absorb(either, self._not(both))\n\n',''),
'cd_b_output6':('col < 7 else self._xor','col <= 6 else self._xor'),
'cd_exact_low':('col in (4, 5) and len(all_columns[col]) == 0', 'col == 4 and len(all_columns[col]) == 0'),
}
for name,(old,new) in mods.items():
    t=src.replace(old,new)
    assert t!=src
    if name=='cd_both': t=t.replace('EXTRA_ONE = {4: 1}','EXTRA_ONE = {}')
    path=p/(name+'.py');path.write_text(t)
    spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod);c=mod.build_circuit();c.validate();print(name,c.gatecost().total,c.partial_product_count,flush=True)
