from pathlib import Path
folder=Path('/home/guoliang/multiplier/experiments/7/candidate_g0007_0010')
src=(folder/'trial_factoring.py').read_text()
src=src.replace('COMP_COLS = (10, 11, 13, 15, 18)', 'COMP_COLS = (10, 11, 13, 15)')
needle='''        for col in self.COMP_COLS + self.ROUND_COLS:
            all_columns[col].append(one)
        return all_columns
'''
replacement='''        for col in self.COMP_COLS + self.ROUND_COLS:
            all_columns[col].append(one)
        # Parent B's exact shared top-Booth-row expression: pos*m[k] |
        # neg*~m[k] == (pos|neg) & ~(q[7] XOR m[k]). Apply only after
        # both source layouts are complete: old G observations stay stable.
        for m, q in ((a, b), (c, d)):
            pos = self._and(self._not(q[8]), q[7])
            neg = self._and(q[8], self._not(q[7]))
            active = self._or(pos, neg)
            for k in range(2, 9):
                original = self._or(self._and(pos, m[k]), self._and(neg, self._not(m[k])))
                new = self._and(active, self._not(self._xor(q[7], m[k])))
                if k == 8:
                    original, new = self._not(original), self._not(new)
                bucket = all_columns[8 + k]
                if original in bucket:
                    bucket[bucket.index(original)] = new
        return all_columns
'''
assert needle in src
src=src.replace(needle,replacement)
(folder/'trial_fused.py').write_text(src)
