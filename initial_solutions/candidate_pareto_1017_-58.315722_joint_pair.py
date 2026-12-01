"""Primitive Booth sum with cut-two G columns and local selector factoring.

The cut-two, low-column compression and correction layout is parent one's
coherent higher-accuracy architecture. Parent two contributes its exact
three-adjacent-Booth-selector simplification, applied only while constructing
AND gates; its cut-four G/compensation layout is incompatible with this tree.
No post-build circuit rewrite is performed. The simplification saves six
output-reachable AND gates without changing raw output on the configured
stimulus (sample-based equivalence, not a formal proof).
The fourth nonconstant slot in final pre-compression column 3 is omitted;
this saves three reachable weighted gates on the configured stimulus.
"""
from __future__ import annotations
from tools.circuit_kit.circuit.multiplier.tap2_9bit_multiplier import Circuit, MultiplierCircuit, WIDTH, OUT_WIDTH, OUT_TOTAL

class Candidate(MultiplierCircuit):
    PROD_CUT_A = 2
    PROD_CUT_B = 2
    COMP_COLS = (10, 11, 13, 15)  # Column 18 is outside reachable output bits.
    ROUND_COLS: tuple[int, ...] = ()


    def xor_operands(self, n):
        """Recognize a three-primitive XOR only for local Booth factoring."""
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
        """Factor adjacent Booth selectors while constructing their local cone.

        For successive multiplier bits low/mid/high, the recognized
        (~(mid XOR low)) & (high XOR mid) is expressed as
        ~(high & (mid | low)) & (high | (mid & low)). Both are identical
        truth tables; the latter can share Booth selector subexpressions.
        No existing nodes, buses, or completed graph are replaced.
        """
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
            low = next(i for i in ml if i != mid)
            high = next(i for i in hm if i != mid)
            if not all(self.nodes[i].kind in ('IN_B', 'IN_D') for i in (low, mid, high)):
                continue
            union = self._or(mid, low)
            intersection = super()._and(mid, low)
            return super()._and(self._not(super()._and(high, union)), self._or(high, intersection))
        return super()._and(a, b)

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

    def _one_product_columns(self, q, m, zero, one, cut):
        cols: list[list[int]] = [[] for _ in range(OUT_WIDTH)]
        num_steps = (WIDTH + 1) // 2
        x_and = self._not(self._and(m[0], m[1]))
        x_or = self._not(self._or(m[0], m[1]))
        d = []
        for step in range(num_steps):
            h, generated_m, low = self._qsub(q, step, zero)
            if step == 0:
                generated_one = q[0]
            elif step == 4:
                generated_one = self._and(self._not(generated_m), low)
            else:
                generated_one = self._xor(generated_m, low)
            if step == 4:
                two = zero
                negative = self._and(generated_m, self._not(low))
            elif step == 0:
                two = self._and(self._not(generated_one), q[1])
                negative = q[1]
            else:
                two = self._and(self._not(generated_one), self._xor(h, generated_m))
                negative = q[2 * step + 1]
            q_bits_of_step = 9 if step == 4 else 10

            def place(col, node):
                if col < cut:
                    return
                cols[col].append(node)
            mk_xor_list = []
            if two != zero:
                for k in range(2):
                    mk_xor_list.append(None)
                for k in range(2, 9):
                    mk_xor_list.append(self._xor(q[2 * step + 1], self._bit(m, k, zero)))

            def get_xor(col):
                if col >= len(mk_xor_list):
                    return mk_xor_list[-1]
                return mk_xor_list[col]
            if two == zero:
                p = x_and
                generated_q = x_or
                a = self._or(self._and(generated_one, m[2]), self._and(negative, self._not(m[2])))
                b = self._or(self._and(generated_one, m[1]), self._and(negative, self._and(p, self._not(generated_q))))
                c = self._or(self._and(self._or(generated_one, negative), m[0]), d[-1])
                d_tmp = self._and(negative, generated_q)
            else:
                p = self._or(self._and(q[2 * step + 1], x_and), self._and(self._not(q[2 * step + 1]), m[1]))
                generated_q = self._and(q[2 * step + 1], x_or)
                a = self._or(self._and(generated_one, get_xor(2)), self._and(two, p))
                b = self._or(self._and(generated_one, self._and(p, self._not(generated_q))), self._and(two, m[0]))
                if step == 0:
                    c = self._and(generated_one, m[0])
                    d_tmp = generated_q
                else:
                    c = self._or(self._and(generated_one, m[0]), d[-1])
                    d_tmp = self._and(self._not(self._and(q[2 * step], q[2 * step - 1])), generated_q)
            d.append(d_tmp)
            place(2 * step, c)
            place(2 * step + 1, b)
            place(2 * step + 2, a)
            if two == zero:
                place(2 * step + 2, d_tmp)
            for k in range(3, q_bits_of_step):
                if two == zero:
                    mk = self._bit(m, k, zero)
                    val = self._or(self._and(generated_one, mk), self._and(negative, self._not(mk)))
                else:
                    if step in (1, 2) and 3 <= k <= 8 and k < q_bits_of_step - 1:
                        # Exclusive Booth selectors: gated sign-XORs reproduce
                        # the five-input cell with only primitive gates.
                        val = self._or(self._and(generated_one, get_xor(k)),
                                       self._and(two, get_xor(k - 1)))
                    else:
                        # Step-0 two = ~q[0] & q[1]; when selected, q[1] is 1.
                        # Its k=3 lower operand is therefore ~m[2], avoiding an
                        # otherwise live XOR; the k=2 cell is overwritten below.
                        lower = self._not(m[2]) if step == 0 and k == 3 else get_xor(k - 1)
                        val = self._or(self._and(generated_one, get_xor(k)), self._and(two, lower))
                if k == q_bits_of_step - 1:
                    val = self._not(val)
                place(2 * step + k, val)
        for k in range(2, 9):
            # Parent two's exact top Booth row identity; keep low boundaries intact.
            pos = self._and(self._not(q[8]), q[7])
            neg = self._and(q[8], self._not(q[7]))
            active = self._or(pos, neg)
            old = self._or(self._and(pos, m[k]), self._and(neg, self._not(m[k])))
            new = self._and(active, self._not(self._xor(q[7], m[k])))
            if k == 8:
                old, new = self._not(old), self._not(new)
            assert cols[8 + k].count(old) == 1
            cols[8 + k][cols[8 + k].index(old)] = new
        # Both product rows intentionally carry the same weight-two correction.
        cols[2][:] = [zero, one]
        assert len(cols[3]) == 2
        node = self.nodes[cols[3][1]]
        assert node.kind == 'OR'
        cols[3][1] = node.inputs[0]
        return cols

    def _product_columns(self, a, b, c, d, zero, one):
        all_columns = [[] for _ in range(OUT_TOTAL)]
        for builder, left, right, cut in ((self._one_product_columns, a, b, self.PROD_CUT_A), (self._one_product_columns, c, d, self.PROD_CUT_B)):
            product = builder(right, left, zero, one, cut)
            for col in range(OUT_WIDTH):
                all_columns[col].extend(product[col])
        for col in self.COMP_COLS + self.ROUND_COLS:
            all_columns[col].append(one)
        # Original column 2 contains [ZERO, ONE, ZERO, ONE]. Removing its
        # two redundant ZERO slots changes compressor grouping and leaves the
        # existing ONE correction slots intact; no new compensation is needed.
        # Positions refer to the original layout and are removed backwards.
        for column, position in ((2, 2), (2, 0)):
            del all_columns[column][position]
        # Exact weighted identity: two ONEs in column 2 contribute one
        # ONE in column 3. Insert before existing signals so the custom
        # approximate compressor retains its original grouping and outputs.
        all_columns[2].clear()
        all_columns[3].insert(0, one)
        x, y, z = all_columns[9][0], all_columns[9][4], all_columns[10][4]
        del all_columns[9][4]
        del all_columns[9][0]
        del all_columns[10][4]
        all_columns[9].insert(0, self._xor(x, y))
        all_columns[10].insert(0, self._or(self._and(x, y), z))
        # Original slot (3, 4) is low-weight; dropping it preserves the
        # accurate high-column architecture while reducing its reachable cone.
        del all_columns[3][4]
        return all_columns

    def _compress_columns(self):
        all_columns = self._columns
        zero, one = (self._zero, self._one)
        for col in range(OUT_TOTAL):
            compressor_index = 0
            while len(all_columns[col]) >= 3:
                x0, x1, x2 = (all_columns[col].pop(), all_columns[col].pop(), all_columns[col].pop())
                # Use the inherited exact constant-aware compressor for the first
                # column-three triple; retain the tuned second approximate triple.
                # This trades one reachable gate for a small measured EVM gain.
                if col == 3 and compressor_index == 1:
                    ac = self._and(x0, x2)
                    b_or_ac = self._or(x1, ac)
                    a_or_c = self._or(x0, x2)
                    carry = self._and(b_or_ac, a_or_c)
                    total = self._xor(b_or_ac, a_or_c)
                else:
                    total, carry = self._add3(x0, x1, x2)
                compressor_index += 1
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
                outputs.append(self._or(bucket[0], carry) if col <= 6 else self._xor(bucket[0], carry))
                carry = self._and(bucket[0], carry)
            else:
                total, carry = self._add3(bucket[0], bucket[1], carry)
                outputs.append(total)
        self.output_ids = [zero] * 6 + outputs[6:18] + [outputs[17]]

def build_circuit():
    return Candidate()._build_circuit()


# Arithmetic-targeted replacement at a measured compressor position.
class _ArithmeticParent(Candidate):
    pass

class Candidate(_ArithmeticParent):
    def setup(self):
        self._joint_phase = False
        self._joint_calls = 0
        return super().setup()

    def _compress_columns(self):
        self._joint_phase = True
        try:
            return super()._compress_columns()
        finally:
            self._joint_phase = False

    def _fa(self, x, y, z):
        if self._joint_phase:
            index = self._joint_calls
            self._joint_calls += 1
            if index == 0:
                return self._or(self._or(x,y),z), self._and(y,z)
        return super()._fa(x,y,z)

def build_circuit():
    return Candidate()._build_circuit()



# Second arithmetic-guided local update, retaining the first compressor update.
_PairParent = Candidate

class Candidate(_PairParent):
    def setup(self):
        self._pair_phase = False
        self._pair_calls = 0
        return super().setup()

    def _compress_columns(self):
        self._pair_phase = True
        try:
            return super()._compress_columns()
        finally:
            self._pair_phase = False

    def _fa(self, x, y, z):
        if self._pair_phase:
            index = self._pair_calls
            self._pair_calls += 1
            if index == 1:
                return self._xor(y, z), self._and(y, z)
        return super()._fa(x, y, z)

def build_circuit():
    return Candidate()._build_circuit()
