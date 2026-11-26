# Local gate-cleanup verification (candidate_g0002_0003)

Frozen parent: `experiments/2/candidate_g0002_0003/parent.py`, cost **1067**, EVM **-58.291617784559755 dB**, pre-compression slots **100**, bias **0.26568061427066203**, RMSE **0.2938047836767546**, maximum absolute error **0.671875**. Evaluated with `python gate_cost.py PATH` and `python eval.py PATH --stimulus-file /home/guoliang/multiplier/stimulus.npy` (1,050,624 cases).

## Boundary trace / semantic interface

Parent columns 0–1 have no slots; column 2 contains `[ZERO, ONE, ZERO, ONE]`; initial column 3 has two slots, including an explicit buffered compensation `OR(AND(IN_A[?], …), ZERO)`. Column 4 has seven slots, including three buffered compensation signals; columns 5–7 have respectively six, eight, eight slots. Compression reduces columns 2–8 to lengths `[2,1,2,1,2,1,2]`. The column-3 special compressor consumes `(ONE, buffered compensation column-3 signal, other product-column-3 signal)` and produces *both* a sum remaining in column 3 and a carry added to column 4. The carry chain from column 2 runs through the compressed columns; column 6 produces evaluator rounding bit 6 (computed with OR rather than XOR for the one-slot case), and column 7 starts retained data. The final output forces bits 0–5 to zero and repeats output bit 17 as sign bit 18. Compensation ONE slots at columns 10, 11, 13, 15, 18 are retained.

Named local interface for the accepted exact replacement: input signals are the four **compensation source bits** `g3_first=AND(...)` (parent node 420), `g4_first=AND(...)` (421), `g4_second=OR(...)` (91), `g4_third=OR(...)` (425), together with constant ZERO; the four outputs, jointly ordered `[column3.g3_first, column4.g4_first, column4.g4_second, column4.g4_third]`, replace `[OR(g3_first,ZERO), OR(g4_first,ZERO), OR(NOT(NOT(g4_second)),ZERO), OR(NOT(NOT(g4_third)),ZERO)]`. Their fanout consumers are their four weighted column slots and, transitively, column-3/4 compressor sum and carry, higher-column compressor carries, the final carry chain, rounding bit 6, output bit 7 and all reachable higher outputs. The signals (not numeric node IDs) define the specification; numeric IDs above only locate frozen parent's sources. The local input space is four arbitrary bits, all 16 combinations allowed. Each output identity holds for both values of its bit; thus **all 16 joint vectors are exactly preserved**, independently of which states are reachable from actual multiplier inputs. Exhaustive local truth-table status: **SAT (equivalence proven over complete legal local interface)**, no independent don't-cares, no timeout. This is a small construction-time identity fold, not whole-circuit optimization. Local buffered-cone cost: four OR cells = 4; replacement = 0; inserted-cone saving = 4. The double NOTs have zero cost and are identity. Exact sampled raw 19-bit comparison over all 1,050,624 configured stimulus entries: **0 mismatches**; this is a sample check, whereas the local identity proof is exhaustive.

## Trial funnel (all costs weighted, slots always 100)

| trial | cost | EVM dB | result |
|---|---:|---:|---|
| parent | 1067 | -58.291618 | frozen baseline |
| native XOR throughout product/helper | 1064 | -57.296371 | ineligible; changed earlier approximate cone |
| force carry entering column 6 to ZERO | 1051 | -57.889712 | eligible but dominated by archived (986.2, -57.900191, 93) |
| force carry entering column 6 to ONE | 1051 | -53.203216 | ineligible |
| predict carry from AND of column-4 two-row signals | 1064 | -57.509028 | ineligible |
| predict bit 6 from carry majority | 1065 | -51.012729 | ineligible |
| predict bit 6 from first column-6 bit | 1065 | -52.387601 | ineligible |
| predict bit 6 from second column-6 bit | 1065 | -53.070944 | ineligible |
| predict bit 6 from incoming carry | 1065 | -51.791081 | ineligible |
| native XOR restricted to outputs | 1072 | -58.291618 | exact but cost regression |
| native XOR restricted to compressor | 1067 | -58.291618 | no improvement |
| individually fold each OR(x,ZERO) compensation buffer | 1066 | -58.291618 | exact, cost -1 each |
| **fold all four buffers** | **1063** | **-58.291618** | **selected** |

Other screened trials: swap rounding bit-6 OR for XOR/AND and replace special column-3 compressor with `_add3`: cost unchanged at 1067. Stage-restricted `_or_absorb` and redundant product sign-branch cleanup: 1067; no weighted saving. Alternatives retained solely under this directory. Exact candidates were judged by original Q4.7 full evaluator, not local sums. The parent’s special compressor is not generally an exact three-bit full adder; no unsafe algebraic replacement was retained. Direct low-carry predictors with new reachable logic can be costlier than expected; all reported costs are complete output-reachable weighted costs.

## Final selection

Delivered `generations/2/candidate_g0002_0003.py`: complete cost **1063** (584 AND, 479 OR, 275 zero-cost NOT), EVM **-58.291617784559755 dB** (< -57.6), pre-compression slots **100**, MAE **0.25293081034461423**, bias **0.26568061427066203**, RMSE **0.2938047836767546**, maximum absolute error **0.671875**; no rounding-boundary case changes because raw outputs agree with parent on all configured samples. Objective `(1063, -58.291617784559755, 100)` strictly dominates archived parent `(1067, -58.291617784559755, 100)` and is not dominated by any of the other 15 archive records: records with lower cost have worse EVM, while the record with better EVM `(1067.2, -58.34955620145295, 101)` has higher cost and slot count. Eligible Pareto trade-off.

Source inspection confirms no `_optimize_boolean_graph`, no completed-Circuit reconstruction, no global graph replay/canonicalization, and no replacement assignment of `self.nodes` or `self.input_ids`; only the pre-existing normal output-bus assembly assigns `output_ids`. All four compensated pre-compression slots remain present. Every promising changed trial received the complete cost/evaluator checks above; the final delivered source was independently rerun synchronously with both CLI tools.
