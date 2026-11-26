# Local gate-cleanup report: candidate_g0003_0004

Outcome: **no eligible improvement**. Restored `experiments/3/candidate_g0003_0004/parent.py` to `generations/3/candidate_g0003_0004.py`. All cost trials use tap2's complete output-reachable weighted gate cost; equality tests are sample-based, NOT formal equivalence proofs. Full delivery evaluated with `python gate_cost.py generations/3/candidate_g0003_0004.py` and `python eval.py generations/3/candidate_g0003_0004.py --stimulus-file /home/guoliang/multiplier/stimulus.npy`.

## Archive comparison / provenance

| Candidate lineage | Product / compensation difference from target | Compression / output difference | Full cost / EVM dB / slots |
|---|---|---|---|
| Target, also archived g1 `e30bcef` | cuts 4/3; ONE at 10/11/13/15, local col3/4 compensation | FIFO `_add3`; bit-5 carry only, six low bits masked | 996.8 / -57.993316 / 92 |
| Archived g2 `e717fd8` | different approximate compensation | related FIFO compressor/output | 986.2 / -57.900191 / 92 |
| Archived g2 `2175cad` | alternate product deletion and compensation | related arithmetic stages | 960.2 / -57.841586 / 92 |
| Archived g1 `3bb0e8` | different low-slot handling | related compressor/output | 953.2 / -57.654024 / 92 |
| Archived g2 `a7065b1` | more original weighted terms retained | related arithmetic stages | 1057 / -58.291618 / 100 |

The target already contains signed Booth guard factoring at saturated top cells, MUX_XOR coverage in interior digit cells, and carry-only treatment for the masked column five. Archived differences involving alternative weighted-slot removals are algorithmic trade-offs, not a transferable exact local gate cleanup; deletion-layout search was excluded. Some g3 sources contain brittle numeric gate references or substantial changes to both multiplier stages, so neither serves as an isolated verified savings motif for this target. No global post-build optimization was transferred.

## Construction-time trial results

Source candidates motivating constant placement and carry-only ordering: archived `e30bcef`, `2175cad`, and recent g3_0006; MUX_XOR coverage: archived `e30bcef` and recent g3_0006. Preconditions: same weighted column layout and same FIFO compression, unobserved bit-five sum, mutually exclusive Booth select. Frozen target already fulfills all three; trials under this directory test only local source expressions and never replay or optimize a completed graph. Tests use deterministic 10,403-row stride-101 subset of **the configured `stimulus.npy`** and compare raw 19-bit output to frozen target.

| Trial motif | Weighted cost | Slots | Subset raw mismatch | Conclusion |
|---|---:|---:|---:|---|
| ONE placement: front/middle/penultimate; eagerly pair constant in compressor | 996.8 each | 92 | 0 | No reachable savings; these constants start past all low-column corrections |
| Reverse compressor order separately at column 4, 5, 6, 10, or 11 | 996.8 each | 92 | 0 | No independent reachable savings; no reason to combine |
| Booth sign guard rewritten via alternate selector | 1002.8 | 92 | 0 | Extra six OR gates; reject |
| Booth guard via De Morgan / factored form | 996.8 each | 92 | 0 | Reachable costs tie, despite different raw gate mix |
| Top-row MUX_XOR coverage | 1018.4 | 92 | 0 | Increased MUX_XOR weighted cost; reject |
| Factored local compensation | 996.8 | 92 | 0 | Compensation gate is output-unreachable in target; no savings |
| Distributive masked bit-five carry | 996.8 | 92 | 0 | Already effectively shared/folded |
| Masked bit-five carry with MUX_XOR | 1000.6 | 92 | 0 | Increased cost; reject |

No trial reduced weighted reachable cost or honest slot count; all with EVM unchanged are dominated by archived target itself. None is retained, so a full evaluation for each rejected trial would not affect acceptance; the restored final source was fully re-evaluated. Final: cost **996.8**, EVM **-57.99331559074916 dB** (< -57.6), slots **92**; MAE **0.2590682938782095**, RMSE **0.30407027879248544**, maximum absolute error **0.796875**, error rate **0.9884830348440545**, 1,050,624 cases. Source contains no `_optimize_boolean_graph`, completed-DAG reconstruction, or replacement of `self.nodes`, `input_ids`, or `output_ids` with another Circuit's graph; its normal final-stage `self.output_ids` assignment assembles output bits, as required.
