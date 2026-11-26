"""Standalone three-stage candidate; generic arithmetic is inherited from tap2."""
from __future__ import annotations
from tools.circuit_kit.circuit.multiplier.tap2_9bit_multiplier import Circuit, MultiplierCircuit, WIDTH, OUT_WIDTH, OUT_TOTAL

class Candidate(MultiplierCircuit):
    # Enable tap2's absorption-aware hash-consing; this removes redundant
    # cones exposed by the reduced Booth correction terms below.
    _USE_ABSORPTION = True
    PROD_CUT_A = 4
    PROD_CUT_B = 4
    COMP_COLS = (10, 11, 13, 15)
    ROUND_COLS: tuple[int, ...] = ()
    MAJ_COLS = (0, 1, 2, 3)
    EXTRA_ONE = {4: 1}


    def _gate(self, kind, *inputs, absorption=False):
        # Distribute only within the two immediate source cones as they are built;
        # the completed multiplier DAG is never traversed or rewritten.
        if getattr(self, '_product_factor_active', False) and kind in ('OR', 'AND') and len(inputs) == 2:
            outer, inner = kind, ('AND' if kind == 'OR' else 'OR')
            left, right = (self.nodes[x] for x in inputs)
            if left.kind == inner and right.kind == inner:
                common = set(left.inputs) & set(right.inputs)
                if common:
                    shared = next(iter(common))
                    x = next(i for i in left.inputs if i != shared)
                    y = next(i for i in right.inputs if i != shared)
                    return super()._gate(inner, shared, super()._gate(outer, x, y, absorption=True), absorption=True)
        return super()._gate(kind, *inputs, absorption=absorption or self._USE_ABSORPTION)

    @staticmethod
    def _bit(bits, index, zero):
        if index < 0:
            return zero
        return bits[min(index, len(bits) - 1)]

    @staticmethod
    def _qsub(q, step, zero):
        return (q[min(2 * step + 1, len(q) - 1)], q[2 * step], q[2 * step - 1] if step else zero)

    def _xor(self, a, b):
        both = self._and(a, b)
        either = self._or(a, b)
        return self._and(either, self._not(both))

    def _one_product_columns(self, q_bits, m_bits, zero, one_const, cut):
        columns: list[list[int]] = [[] for _ in range(OUT_WIDTH)]
        num_steps = (WIDTH + 1) // 2
        x_and = self._not(self._and(m_bits[0], m_bits[1]))
        x_or = self._not(self._or(m_bits[0], m_bits[1]))
        d = []
        self._product_factor_active = True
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
                a = self._or(self._and(one, get_xor(2)), self._and(two, p))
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
                    if step in (1, 2) and k <= 7 and k < q_bits_of_step - 1:
                        cell_neg = negative if step == 0 else self._and(negative, self._not(self._and(m, low)))
                        val = self._xor(cell_neg, self._or(self._and(one, self._bit(m_bits, k, zero)), self._and(two, self._bit(m_bits, k - 1, zero))))
                    else:
                        val = self._or(self._and(one, get_xor(k)), self._and(two, get_xor(k - 1)))
                if k == q_bits_of_step - 1:
                    val = self._not(val)
                place(2 * step + k, val)
        self._product_factor_active = False
        return columns

    def _product_columns_before_compensation(self, a, b, c, d, zero, one):
        all_columns = [[] for _ in range(OUT_TOTAL)]
        for builder, left, right, cut in ((self._one_product_columns, a, b, self.PROD_CUT_A), (self._one_product_columns, c, d, self.PROD_CUT_B)):
            product = builder(right, left, zero, one, cut)
            for col in range(OUT_WIDTH):
                all_columns[col].extend(product[col])
        for col in self.COMP_COLS + self.ROUND_COLS:
            all_columns[col].append(one)
        for col, n in sorted(self.EXTRA_ONE.items()):
            for _ in range(n):
                all_columns[col].append(one)
        one_sel = b[0]
        two = self._and(b[1], self._not(b[0]))
        old = self._or(self._and(one_sel, self._xor(b[1], a[4])), self._and(two, self._xor(b[1], a[3])))
        if all_columns[4][0] == old:
            all_columns[4][0] = self._or(self._and(one_sel, self._xor(b[1], a[4])), self._and(two, self._not(a[3])))
        for m, q in ((a, b), (c, d)):
            pos = self._and(self._not(q[8]), q[7])
            neg = self._and(q[8], self._not(q[7]))
            active = self._or(pos, neg)
            for k in range(2, 9):
                old = self._or(self._and(pos, m[k]), self._and(neg, self._not(m[k])))
                new = self._and(active, self._not(self._xor(q[7], m[k])))
                if k == 8:
                    old = self._not(old)
                    new = self._not(new)
                if old in all_columns[8 + k]:
                    all_columns[8 + k][all_columns[8 + k].index(old)] = new
        return all_columns

    def _compress_columns(self):
        all_columns = self._columns
        zero, one = (self._zero, self._one)
        for col in range(OUT_TOTAL):
            compressor_index = 0
            while len(all_columns[col]) >= 3:
                x0, x1, x2 = (all_columns[col].pop(), all_columns[col].pop(), all_columns[col].pop())
                if col in self.MAJ_COLS and x0 not in (zero, one) and (x1 not in (zero, one)) and (x2 not in (zero, one)):
                    x0x2 = self._and(x0, x2)
                    x1_or_x0x2 = self._or(x1, x0x2)
                    x0_or_x2 = self._or(x0, x2)
                    carry = self._and(x1_or_x0x2, x0_or_x2)
                    compressor_index += 1
                    if col + 1 < OUT_TOTAL:
                        all_columns[col + 1].append(carry)
                    continue
                if col == 3 and compressor_index <= 1:
                    ac = self._and(x0, x2)
                    b_or_ac = self._or(x1, ac)
                    a_or_c = self._or(x0, x2)
                    carry = self._and(b_or_ac, a_or_c)
                    total = self._xor(b_or_ac, a_or_c)
                elif col in (4, 5) and len(all_columns[col]) == 0:
                    # The last low-column sum is discarded at Q4.7 output;
                    # retain its exact majority carry into the next column.
                    carry = self._or(self._and(x0, x1), self._and(x2, self._or(x0, x1)))
                    total = None
                else:
                    total, carry = self._add3(x0, x1, x2)
                compressor_index += 1
                if total is not None:
                    all_columns[col].append(total)
                if col + 1 < OUT_TOTAL:
                    all_columns[col + 1].append(carry)

    def _build_outputs(self):
        all_columns = self._columns
        zero, one = (self._zero, self._one)
        carry = None
        outputs = []
        for col, bucket in enumerate(all_columns):
            bucket = bucket or [zero]
            if carry is None:
                outputs.append(bucket[0] if len(bucket) == 1 else self._xor(bucket[0], bucket[1]))
                if len(bucket) > 1:
                    carry = self._and(bucket[0], bucket[1])
            elif len(bucket) == 1 and bucket[0] == zero:
                outputs.append(carry)
                carry = zero
            elif len(bucket) == 1 and bucket[0] == one:
                outputs.append(self._not(carry))
            elif len(bucket) == 1:
                outputs.append(self._or(bucket[0], carry) if col < 7 else self._xor(bucket[0], carry))
                carry = self._and(bucket[0], carry)
            else:
                total, carry = self._add3(bucket[0], bucket[1], carry)
                outputs.append(total)
        self.output_ids = [zero] * 6 + outputs[6:18] + [outputs[17]]

    def _product_columns_before_compensation_previous(self, a, b, c, d, zero, one):
        """Keep the handoff's explicit row deletion and shifted compensation."""
        columns = self._product_columns_before_compensation(a, b, c, d, zero, one)
        g_0, g_2 = columns[4][0], columns[4][3]
        del columns[4][3]
        del columns[4][2]
        del columns[4][0]
        columns[4].append(g_2)
        columns[5].append(g_0)
        # The handoff subsequently removed this slot and inserted ZERO.
        del columns[4][2]
        columns[4].insert(0, zero)
        return columns

    def _product_columns(self, a, b, c, d, zero, one):
        """Delete two Booth cells and a constant, replacing them with shared
        conditional correction bits before the original compressor. Direct
        signal insertions replace redundant OR-with-ZERO buffer gates.
        """
        columns = self._product_columns_before_compensation_previous(a, b, c, d, zero, one)
        # Reuse the original Booth partial products; capture before removal.
        g_0, g_1 = columns[4][1], columns[4][2]
        del columns[4][3]
        del columns[4][2]
        del columns[4][1]
        g_4 = self._not(g_1)
        g_5 = self._gate('OR', g_0, g_1)
        g_6 = self._gate('OR', g_0, g_4)
        # Match the fixed insertion buffers used by the error table.
        columns[4].append(g_6)
        columns[5].append(g_5)
        return columns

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

def build_circuit():
    return Candidate()._build_circuit()
