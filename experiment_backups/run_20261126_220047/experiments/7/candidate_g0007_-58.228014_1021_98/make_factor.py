from pathlib import Path
folder=Path('/home/guoliang/multiplier/experiments/7/candidate_g0007_0010')
src=(folder/'trial_clean.py').read_text()
# Local rewrite as each Booth gate is created, not graph rewriting.
src=src.replace('        all_columns = [[] for _ in range(OUT_TOTAL)]\n        for builder', '        self._local_factoring = True\n        all_columns = [[] for _ in range(OUT_TOTAL)]\n        for builder')
(folder/'trial_earlyfactor.py').write_text(src)
# Factor shared terms in final output only, and substitute inexpensive XOR
# alternatives precisely where cost sharing might favor it.
src2=(folder/'trial_clean.py').read_text().replace('        self._local_factoring = True\n        all_columns = self._columns\n','        all_columns = self._columns\n',1).replace('    def _build_outputs(self):\n','    def _build_outputs(self):\n        self._local_factoring = True\n')
(folder/'trial_latefactor.py').write_text(src2)
