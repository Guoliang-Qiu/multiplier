"""Screen compatible local layout changes using only configured stimulus rows."""
from pathlib import Path
import importlib.util
import numpy as np
p=Path('/home/guoliang/multiplier/experiments/3/candidate_g0003_0008')
s=(p/'top_rewrite.py').read_text()
variants={
 'cut_both4':s.replace('PROD_CUT_B = 3','PROD_CUT_B = 4'),
 'cut_ab3':s.replace('PROD_CUT_A = 4','PROD_CUT_A = 3'),
 'round6':s.replace('ROUND_COLS = ()','ROUND_COLS = (6,)'),
 'round7':s.replace('ROUND_COLS = ()','ROUND_COLS = (7,)'),
 'drop_comp10':s.replace('COMP_COLS = (10, 11, 13, 15)','COMP_COLS = (11, 13, 15)'),
 'drop_comp11':s.replace('COMP_COLS = (10, 11, 13, 15)','COMP_COLS = (10, 13, 15)'),
 'drop_comp13':s.replace('COMP_COLS = (10, 11, 13, 15)','COMP_COLS = (10, 11, 15)'),
 'drop_comp15':s.replace('COMP_COLS = (10, 11, 13, 15)','COMP_COLS = (10, 11, 13)'),
 'remove_early':s.replace('        columns[5].append(early)','        # Omit this low-weight compensation partial product.'),
}
for key,source in variants.items():
    path=p/('layout_'+key+'.py');path.write_text(source)
    try:
        spec=importlib.util.spec_from_file_location('layout_'+key,path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        cir=module.build_circuit()
        cases=np.load('/home/guoliang/multiplier/stimulus.npy',mmap_mode='r')[::128]
        raw=np.asarray(cir.simulate_many(cases.tolist()),dtype=np.int64)
        ref=(cases[:,0].astype(np.int64)*cases[:,1]+cases[:,2].astype(np.int64)*cases[:,3])/128
        err=ref-np.floor(raw/128+.5)
        score=10*np.log10(np.dot(err,err)/np.dot(ref,ref))
        print(key,cir.gatecost().total,cir.partial_product_count,score,flush=True)
    except Exception as e:
        print(key,type(e).__name__,str(e),flush=True)
