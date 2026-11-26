from pathlib import Path
folder=Path('/home/guoliang/multiplier/experiments/7/candidate_g0007_0010')
src=(folder/'trial_fused.py').read_text()
a=src.index('    def _product_columns_before_compensation_previous(')
b=src.index('\ndef build_circuit():',a)
src=src[:a]+'''    def _product_columns(self, a, b, c, d, zero, one):
        """Drop low weighted Booth slots and split one OR observation across
        adjacent columns. Slot order is retained because approximate compressor
        pairings depend on the original stack order.
        """
        columns = self._product_columns_before_compensation(a, b, c, d, zero, one)
        # The source is the third column-three Booth expression; replacing
        # its OR by its two already-computed operands alters the approximation.
        observation = self.nodes[columns[3][2]]
        assert observation.kind == 'OR'
        low, high = observation.inputs
        columns[3][:] = [columns[3][0], low]
        # Reorder two original OR observations to preserve compressor pairing.
        columns[4][:] = [columns[4][1], columns[4][2],
                         columns[4][4], columns[4][5],
                         columns[4][0], columns[4][3]]
        return columns
''' +src[b:]
# Parent A actually column four g1 was OR 425 and not 421: high is
# placed at col 4 in intermediate and then removed. Preserve that ordering.
src=src.replace('        columns[4].append(high)\n','')
(folder/'trial_clean.py').write_text(src)
