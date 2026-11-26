"""Screen construction-time local approximation and compressor variants."""
from pathlib import Path
import importlib.util
p = Path(__file__).parent
source = (p/'fused_b_rows.py').read_text()
variants = {}
def add(name, a, b):
    assert source.count(a)==1, (name,source.count(a))
    variants[name] = source.replace(a,b)
add('no_extra4', 'EXTRA_ONE = {4: 1}', 'EXTRA_ONE = {}')
add('extra5', 'EXTRA_ONE = {4: 1}', 'EXTRA_ONE = {4: 1, 5: 1}')
add('extra6', 'EXTRA_ONE = {4: 1}', 'EXTRA_ONE = {4: 1, 6: 1}')
add('no_comp10', 'COMP_COLS = (10, 11, 13, 15, 18)', 'COMP_COLS = (11, 13, 15, 18)')
add('no_comp11', 'COMP_COLS = (10, 11, 13, 15, 18)', 'COMP_COLS = (10, 13, 15, 18)')
add('no_comp13', 'COMP_COLS = (10, 11, 13, 15, 18)', 'COMP_COLS = (10, 11, 15, 18)')
add('no_comp15', 'COMP_COLS = (10, 11, 13, 15, 18)', 'COMP_COLS = (10, 11, 13, 18)')
add('round6', 'ROUND_COLS: tuple[int, ...] = ()', 'ROUND_COLS: tuple[int, ...] = (6,)')
add('round7', 'ROUND_COLS: tuple[int, ...] = ()', 'ROUND_COLS: tuple[int, ...] = (7,)')
add('maj_more', 'MAJ_COLS = (0, 1, 2, 3)', 'MAJ_COLS = (0, 1, 2, 3, 4, 5, 6)')
add('maj_all', 'MAJ_COLS = (0, 1, 2, 3)', 'MAJ_COLS = tuple(range(19))')
add('low_compress_more', 'col in (4, 5) and len(all_columns[col]) == 0', 'col in (4, 5, 6) and len(all_columns[col]) == 0')
add('low_compress_less', 'col in (4, 5) and len(all_columns[col]) == 0', 'col == 4 and len(all_columns[col]) == 0')
add('output_or_more', 'col < 7 else self._xor', 'col < 8 else self._xor')
add('remove_ab4', 'cols[4][1] = self._or(selected, two)', 'cols[4][1] = selected')
add('remove_cd4', 'cols[4][1] = self._or(selected, two)', 'cols[4][1] = self._or(selected, two)\n        cols[4][3] = zero')
add('no_cd4_patch', 'cols[4][1] = generated_node.inputs[0]', 'cols[4][1] = generated_node.inputs[0]') # duplicate neutral, exclude
for name, txt in variants.items():
    if name == 'no_cd4_patch': continue
    path = p / (name+'.py')
    path.write_text(txt)
    spec = importlib.util.spec_from_file_location(name,path)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
        circuit = mod.build_circuit()
        circuit.validate()
        print(name, circuit.gatecost().total,circuit.partial_product_count,flush=True)
    except Exception as e:
        print(name,'ERROR',str(e),flush=True)
