"""Trial generation only: retain parent A's weighted partial-product layout."""
from pathlib import Path
base=Path('/home/guoliang/multiplier/generations/7/candidate_g0007_-58.228014_1049_99.py').read_text()
folder=Path('/home/guoliang/multiplier/experiments/7/candidate_g0007_0010')
# Parent B's algebraic common-selector factoring and absorption, activated only
# after original partial products are finished so A's historical G IDs remain valid.
gate='''    def _gate(self, kind, *inputs, absorption=False):
        if getattr(self, "_local_factoring", False) and kind == "OR" and len(inputs) == 2:
            left, right = (self.nodes[x] for x in inputs)
            if left.kind == right.kind == "AND":
                common = set(left.inputs) & set(right.inputs)
                if common:
                    shared = next(iter(common))
                    x = next(i for i in left.inputs if i != shared)
                    y = next(i for i in right.inputs if i != shared)
                    return super()._gate("AND", shared, super()._gate("OR", x, y, absorption=True), absorption=True)
        return super()._gate(kind, *inputs, absorption=absorption or getattr(self, "_local_factoring", False))

'''
# Runtime only during construction; no post-build graph operation.
needle='    def _compress_columns(self):\n'
base=base.replace(needle,gate+needle).replace('        all_columns = self._columns\n        zero, one = (self._zero, self._one)\n        for col in range(OUT_TOTAL):\n', '        self._local_factoring = True\n        all_columns = self._columns\n        zero, one = (self._zero, self._one)\n        for col in range(OUT_TOTAL):\n',1)
(folder/'trial_factoring.py').write_text(base)
# Additional optimization: exact replacement of parent custom xor using tap2 XOR cost 3;
# no need if shared AND/OR terms carry improved reuse; compare complete circuits.
base2=base.replace('''    def _xor(self, a, b):
        both = self._and(a, b)
        either = self._or(a, b)
        return self._and(either, self._not(both))
''','''    # Native shared-kit XOR replaces the three-gate expansion.
''')
# Native xor shifts original gate IDs: thus restore parent xor until partial-product end.
(folder/'trial_factoring.py').write_text(base)
