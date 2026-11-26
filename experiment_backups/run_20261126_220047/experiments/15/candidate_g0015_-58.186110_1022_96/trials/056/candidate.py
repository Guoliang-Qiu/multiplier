"""Joint cut-two Booth multiplier, fused low correction and local Boolean cells.

Parent one supplies column-three Booth row deletion; parent two supplies the
zero-slot correction layout. Their simultaneous deletion failed EVM; here
only one additional G bit is deleted, preserving the second parent's order.
The weight-three approximate compressor and final carry logic remain local.
"""
from __future__ import annotations
from tools.circuit_kit.circuit.multiplier.tap2_9bit_multiplier import MultiplierCircuit, WIDTH, OUT_WIDTH, OUT_TOTAL

class Candidate(MultiplierCircuit):
    # Two original low bits of each Booth product are discarded at construction.
    PROD_CUT_A = 2
    PROD_CUT_B = 2
    COMP_COLS = (10, 11, 13, 15)  # Column 18 is outside reachable output bits.


    @staticmethod
    def _bit(bits, index, zero):
        if index < 0:
            return zero
        return bits[min(index, len(bits) - 1)]

    @staticmethod
    def _qsub(q, step, zero):
        return (q[min(2 * step + 1, len(q) - 1)], q[2 * step], q[2 * step - 1] if step else zero)

    def _xor(self, a, b):
        # A primitive-only XOR exposes reusable AND/OR terms for Booth and adders.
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
                        # Under step-zero two, q[1] is one: its entire lower
                        # sign-XOR cone reduces to ~m[k-1] (not just k=3).
                        lower = self._not(m[k - 1]) if step == 0 else get_xor(k - 1)
                        val = self._or(self._and(generated_one, get_xor(k)), self._and(two, lower))
                if k == q_bits_of_step - 1:
                    val = self._not(val)
                place(2 * step + k, val)
        for k in range(2, 9):
            # Shared exact top Booth row identity: factor the mutually exclusive
            # positive/negative recoding terms into active & XNOR.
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
        for col in self.COMP_COLS:
            all_columns[col].append(one)
        # Parent two removes the ZERO correction slots (not the two ONEs).
        # This changes column-two compressor order; preserve the original
        # ascending order of all remaining bits.
        del all_columns[2][2]
        del all_columns[2][0]
        # Parent two removes zero correction placeholders; parent one identifies
        # the second low Booth row contribution as dispensable. This single
        # deletion retains the remaining column-three order and its compressor.
        del all_columns[3][1]
        # Retain shared pre-compression observations before slot removal.
        observation_8_6 = all_columns[8][6]
        # Delete original (column, position) pairs in descending order.
        del all_columns[10][5]
        del all_columns[10][3]
        del all_columns[9][6]
        del all_columns[8][9]
        del all_columns[8][7]
        del all_columns[8][5]
        del all_columns[8][3]
        del all_columns[8][2]
        del all_columns[7][5]
        del all_columns[7][1]
        del all_columns[6][7]
        del all_columns[6][6]
        del all_columns[6][4]
        del all_columns[6][3]
        del all_columns[6][2]
        del all_columns[6][1]
        del all_columns[6][0]
        del all_columns[5][3]
        del all_columns[4][5]
        del all_columns[4][4]
        del all_columns[4][2]
        del all_columns[3][0]
        all_columns[10].append(one)
        all_columns[9].append(one)
        all_columns[8].append(observation_8_6)
        return all_columns

    def _compress_columns(self):
        all_columns = self._columns
        for col in range(OUT_TOTAL):
            compressor_index = 0
            while len(all_columns[col]) >= 3:
                x0, x1, x2 = (all_columns[col].pop(), all_columns[col].pop(), all_columns[col].pop())
                # The parent's column-three carry/sum changes the low-bit
                # approximation; every other 3:2 cell uses tap2's _add3.
                if col == 3 and compressor_index <= 1:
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
        # Clip low six output bits and approximate early ripple sums
        # with OR only through column six; later columns keep exact XOR sums.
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
