"""Enumerate select local, construction-time restructuring combinations."""
from pathlib import Path
import importlib.util
p=Path(__file__).parent
src=(p/'fused_b_rows.py').read_text()
for mask in (1,2,3):
    text=src.replace('SIDE_MASK = 0',f'SIDE_MASK = {mask}')
    (p/f'side_mask_{mask}.py').write_text(text)
for k in (3,4,5,6,7,8,9,10):
    text=src.replace('MAJ_COLS = (0, 1, 2, 3)',f'MAJ_COLS = (0, 1, 2, 3, {k})')
    (p/f'maj_{k}.py').write_text(text)
for col in (4,5,6,7):
    text=src.replace('EXTRA_ONE = {4: 1}',f'EXTRA_ONE = {{4: 1, {col}: 1}}')
    (p/f'one_{col}.py').write_text(text)
for name in (f'maj_{i}' for i in (3,4,5,6,7,8,9,10)):
    path=p/f'{name}.py';spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod);c=mod.build_circuit();c.validate();print(name,c.gatecost().total,c.partial_product_count,flush=True)
