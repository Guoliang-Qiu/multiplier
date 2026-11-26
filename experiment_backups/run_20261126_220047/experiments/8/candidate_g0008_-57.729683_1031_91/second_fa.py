"""Standalone three-stage candidate; generic arithmetic is inherited from tap2."""
from __future__ import annotations
from tools.circuit_kit.circuit.multiplier.tap2_9bit_multiplier import MultiplierCircuit, WIDTH, OUT_WIDTH, OUT_TOTAL

class Candidate(MultiplierCircuit):
    def _mux_xor(self, a, b, c, d, e):
        # Exact local primitive realization for the four-gate-only target.
        return self._xor(e, self._or(self._and(a, b), self._and(c, d)))

    def _xor(self, a, b):
        # Three-unit AND/OR decomposition shares intermediate terms with Booth
        # selectors and the subsequent compressor tree.
        both = self._and(a, b)
        either = self._or(a, b)
        return self._and_absorb(either, self._not(both))

    PROD_CUT_A = 4
    PROD_CUT_B = 3
    COMP_COLS = (10, 11, 13, 15)
    ROUND_COLS = ()


    @staticmethod
    def _bit(bits, index, zero):
        if index < 0:
            return zero
        return bits[min(index, len(bits) - 1)]

    @staticmethod
    def _qsub(q, step, zero):
        return (q[min(2 * step + 1, len(q) - 1)], q[2 * step], q[2 * step - 1] if step else zero)

    # Parent 90: locally factor a Booth three-bit selector during construction;
    # this is not a completed-circuit DAG rewrite.
    def xor_operands(self, n):
        node = self.nodes[n]
        if node.kind != 'AND':
            return None
        for a, b in (node.inputs, node.inputs[::-1]):
            na, nb = (self.nodes[a], self.nodes[b])
            if na.kind == 'OR' and nb.kind == 'NOT':
                inner = self.nodes[nb.inputs[0]]
                if inner.kind == 'AND' and set(inner.inputs) == set(na.inputs):
                    return na.inputs
        return None

    def _and(self, a, b):
        for n, x in ((a, b), (b, a)):
            node = self.nodes[n]
            if node.kind != 'NOT':
                continue
            ml = self.xor_operands(node.inputs[0])
            hm = self.xor_operands(x)
            if not ml or not hm:
                continue
            overlap = set(ml) & set(hm)
            if len(overlap) != 1:
                continue
            mid = next(iter(overlap))
            low = next((i for i in ml if i != mid))
            high = next((i for i in hm if i != mid))
            if not all((self.nodes[i].kind in ('IN_B', 'IN_D') for i in (low, mid, high))):
                continue
            union = self._or(mid, low)
            intersection = super()._and(mid, low)
            return super()._and(self._not(super()._and(high, union)), self._or(high, intersection))
        return super()._and(a, b)

    def _fa(self, a, b, cin):
        # Exact parity/majority full adder: try sharing construction-time
        # expressions with the Booth product and final ripple adder.
        ab = self._xor(a, b)
        return self._xor(ab, cin), self._or(self._and(a, b), self._and(ab, cin))

    def _one_product_columns(self, q_bits, m_bits, zero, cut):
        """Single qgl dual-approx product's 18 column lists (low ``cut`` pruned)."""
        columns: list[list[int]] = [[] for _ in range(OUT_WIDTH)]
        num_steps = (WIDTH + 1) // 2
        x_and = self._not(self._and(m_bits[0], m_bits[1]))
        x_or = self._not(self._or(m_bits[0], m_bits[1]))
        d = []
        for step in range(num_steps):
            h, m, low = self._qsub(q_bits, step, zero)
            if step == 0:
                one = q_bits[0]
            elif step == 4:
                one = self._and(self._not(m), low)
            else:
                one = self._xor(m, low)
            if step == 4:
                two = zero
                negative = self._and(m, self._not(low))
            elif step == 0:
                two = self._and(self._not(one), q_bits[1])
                negative = q_bits[1]
            else:
                two = self._and(self._not(one), self._xor(h, m))
                negative = q_bits[2 * step + 1]
            q_bits_of_step = 9 if step == 4 else 10

            def place(col, node):
                if col < cut:
                    return
                columns[col].append(node)
            mk_xor_list = []
            if two != zero:
                for k in range(2):
                    mk_xor_list.append(None)
                for k in range(2, 9):
                    mk_xor_list.append(self._xor(q_bits[2 * step + 1], self._bit(m_bits, k, zero)))

            def get_xor(col):
                if col >= len(mk_xor_list):
                    return mk_xor_list[-1]
                return mk_xor_list[col]
            if two == zero:
                p = x_and
                q = x_or
                a = self._or(self._and(one, m_bits[2]), self._and(negative, self._not(m_bits[2])))
                b = self._or(self._and(one, m_bits[1]), self._and(negative, self._and(p, self._not(q))))
                c = self._or(self._and(self._or(one, negative), m_bits[0]), d[-1])
                d_tmp = self._and(negative, q)
            else:
                p = self._or(self._and(q_bits[2 * step + 1], x_and), self._and(self._not(q_bits[2 * step + 1]), m_bits[1]))
                q = self._and(q_bits[2 * step + 1], x_or)
                # Digit selection is exclusive: move the negative toggle into
                # e of a MUX_XOR and avoid the dedicated bit-2 XOR.
                a = self._mux_xor(one, m_bits[2], two, p,
                                  self._and(one, q_bits[2 * step + 1]))
                b = self._or(self._and(one, self._and(p, self._not(q))), self._and(two, m_bits[0]))
                if step == 0:
                    c = self._and(one, m_bits[0])
                    d_tmp = q
                else:
                    c = self._or(self._and(one, m_bits[0]), d[-1])
                    d_tmp = self._and(self._not(self._and(q_bits[2 * step], q_bits[2 * step - 1])), q)
            d.append(d_tmp)
            place(2 * step, c)
            place(2 * step + 1, b)
            place(2 * step + 2, a)
            if two == zero:
                place(2 * step + 2, d_tmp)
            for k in range(3, q_bits_of_step):
                if two == zero:
                    mk = self._bit(m_bits, k, zero)
                    val = self._or(self._and(one, mk), self._and(negative, self._not(mk)))
                else:
                    if step in (0, 1, 2, 3) and 3 <= k <= 8 and k < q_bits_of_step - 1:
                        # For every non-top row, mutually exclusive Booth digits
                        # expose (one & bit[k]) | (two & bit[k-1]); sign
                        # correction toggles precisely the selected digit.
                        cell_neg = negative if step == 0 else self._and(negative, self._or(one, two))
                        # Shared kit port order: (a, b, c, d, e).
                        val = self._mux_xor(one, self._bit(m_bits, k, zero),
                                            two, self._bit(m_bits, k - 1, zero), cell_neg)
                    elif k == q_bits_of_step - 1 and step < 4:
                        # At the saturated top cell get_xor(9) == get_xor(8);
                        # factor the common XOR signal and reuse the sign guard.
                        val = self._and(self._or(one, two), get_xor(k - 1))
                    else:
                        val = self._or(self._and(one, get_xor(k)), self._and(two, get_xor(k - 1)))
                if k == q_bits_of_step - 1:
                    val = self._not(val)
                place(2 * step + k, val)
        return columns

    def _product_columns_before_compensation(self, a, b, c, d, zero, one):
        all_columns = [[] for _ in range(OUT_TOTAL)]
        for left, right, cut in ((a, b, self.PROD_CUT_A), (c, d, self.PROD_CUT_B)):
            product = self._one_product_columns(right, left, zero, cut)
            for col in range(OUT_WIDTH):
                all_columns[col].extend(product[col])
        for col in self.COMP_COLS + self.ROUND_COLS:
            all_columns[col].append(one)
        return all_columns

    def _compress_columns(self):
        # Same exact 3:2 compressor semantics, but choose the earliest
        # triplet to expose shared arithmetic cones and constant propagation.
        for col in range(19):
            bucket = self._columns[col]
            while len(bucket) >= 3:
                x, y, z = bucket.pop(0), bucket.pop(0), bucket.pop(0)
                total, carry = self._add3(x, y, z)
                bucket.append(total)
                if col < 18:
                    self._columns[col + 1].append(carry)

    def _build_outputs(self):
        all_columns = self._columns
        zero, one = (self._zero, self._one)
        carry = None
        outputs = []
        for col, bucket in enumerate(all_columns):
            bucket = bucket or [zero]
            if carry is None:
                outputs.append(bucket[0] if len(bucket) == 1 else self._ha(bucket[0], bucket[1])[0])
                if len(bucket) > 1:
                    carry = self._and(bucket[0], bucket[1])
            elif len(bucket) == 1 and bucket[0] == zero:
                outputs.append(carry)
                carry = zero
            elif len(bucket) == 1 and bucket[0] == one:
                outputs.append(self._not(carry))
            elif len(bucket) == 1:
                total, carry = self._ha(bucket[0], carry)
                outputs.append(total)
            elif col == 5 and len(bucket) == 2:
                # Column five is masked at the output: construct only its
                # majority carry, not the unobserved full-adder sum.
                x, y = bucket
                xy = self._and(x, y)
                carry = self._and(self._or(x, y), self._or(carry, xy))
                outputs.append(zero)
            else:
                total, carry = self._add3(bucket[0], bucket[1], carry)
                outputs.append(total)
        self.output_ids = [zero] * 6 + outputs[6:18] + [outputs[17]]

    def _product_columns(self, a, b, c, d, zero, one):
        """Remove two original low-column slots; locally compensate with retained input OR.

        The compression and output stages remain exactly those of the parent.
        Positions refer to the parent's original pre-compression columns.
        """
        columns = self._product_columns_before_compensation(a, b, c, d, zero, one)
        del columns[3][1]
        del columns[3][0]
        columns[4].append(self._mux_xor(d[1], d[0], d[1],
                                        self._not(c[2]), self._and(d[0], c[3])))
        del columns[4][6]
        columns[4].append(one)
        del columns[4][1]
        columns[4].append(zero)
        del columns[4][6]
        # Parent's original (4, 4) and (4, 2), removed in descending order.
        del columns[4][4]
        del columns[4][2]
        columns[4].append(self._or(d[0], d[1]))
        return columns

def build_circuit():
    return Candidate()._build_circuit()
