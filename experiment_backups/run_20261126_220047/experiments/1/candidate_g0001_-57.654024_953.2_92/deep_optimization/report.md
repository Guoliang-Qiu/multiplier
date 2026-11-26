# Construction-time local motif transfer and verification

Assigned delivery: `generations/1/candidate_g0001_0000.py`; frozen handoff `partial_product_candidate.py`, original parent `parent.py`. Shared tap2 gate implementation inspected: AND/OR=1, XOR=3, MUX_XOR=4.8, with `(a,b,c,d,e)` ports; native absorption and hash-consing are retained. All reported slot counts are recorded immediately before compression by the shared base implementation. External stimulus is `/home/guoliang/multiplier/stimulus.npy`, 1,050,624 cases.

## Related source deltas (archive complete-circuit observations)

| Source archive prefix | Objectives (cost, EVM dB, slots) | Relevant construction-stage difference from handoff | Applicability |
| --- | --- | --- | --- |
| `d10e8d2e` (original parent lineage) | (969.2, -57.841586, 92) | Low-column conditional observation compensation, numeric node references; compressor/output broadly same | Numeric references not safe after gate changes; handoff already replaces removed slot with ONE |
| `095977f9` | (963.2, -57.815180, 92) | Local `_gate` distributivity of two terms sharing an operand; CD column-4 sum/carry semantic signal capture, replacing XOR with OR | Factoring compatible; CD correction separately tested with target |
| `0c9538d4` | (958.2, -57.776113, 93) | Booth negative guard `negative & ~(generated_m & low)` and shared selector factoring, low carry-only schedule; different CD approximation and compensations | Guard compatible, but existing compressor is approximate and must be preserved; do not import its deletion layout |
| `943f34ba` | (965.2, -57.652772, 91) | Output-dead correction omission (already present), local Boolean factoring in related lineage, additional low-column compensation changes | Slot-removal transfer is not a local cleanup; numeric-node compensation incompatible with changed allocations |
| `5afef687` | (963.2, -57.616688, 90) | Booth guard and XOR absorption, unlike target CD triple and multiple low-column corrections | Guard compatible; digit/slot deletion not compatible without redesign |

`generations/1/candidate_g0001_0001.py` and `_0004.py` also contain the Booth-guard motif, but generation-1 measured objective reports are unavailable. Source filenames above refer to `generations/pareto_archive/candidate_<prefix>*.py`. No post-build optimizer motif was transferred. Existing output bit-18 alias, low-bit carry-only behavior, MUX_XOR coverage, truncation and approximations were left intact.

## Standalone and combined experiments

| Trial under this directory | Gate cost | EVM dB | Slots | Outcome |
| --- | ---: | ---: | ---: | --- |
| `baseline.py` | 961.2 | -57.65402447296011 | 92 | Frozen heuristic handoff |
| `factor.py` | **953.2** | -57.65402447296011 | 92 | Retained: local common-operand distributivity before inherited tap2 gate allocation |
| `guard.py` | 957.2 | -57.65402447296011 | 92 | Exact Booth guard simplification, but less saving than factoring |
| `xor_absorb.py` | 961.2 | -57.65402447296011 | 92 | Already folded by inherited absorption; neutral |
| `factor_guard.py` | 953.2 | -57.65402447296011 | 92 | Booth guard saving already exposed by factoring; no incremental saving |
| `factor_xor.py` | 953.2 | -57.65402447296011 | 92 | No incremental saving |
| `factor_guard_xor.py` | 953.2 | -57.65402447296011 | 92 | No incremental saving |
| `factor_cd_or.py` | 951.2 | -57.56632164757246 | 92 | Rejected: combined CD local approximation violates strict EVM <-57.6 dB |

The archived `095977f9` CD motif's precondition was explicitly verified: current CD column-4 XOR sum and column-5 AND carry contain the same two semantic operands. The EVM limit, not structural incompatibility, rejects the combination. The guard factoring precondition is Booth step 1/2 digit exclusivity; already realized in shared selector cones after the retained factoring. A proposed blanket compression reorder or extra deletion search was not pursued: current compressor intentionally drops low sums and the handoff already explored deletion layouts.

## Reachability, raw equality, delivery

The baseline has 1,140 output-reachable nodes (446 AND, 397 OR, 235 NOT, 1 XOR, 24 MUX_XOR). `factor.py` has 1,132 (442 AND, 393 OR, 235 NOT, 1 XOR, 24 MUX_XOR), so the measured 8.0 savings are four AND plus four OR, not stranded intermediate gates. Both designs have 92 honest pre-compression slots. A vectorized evaluation of the constructed DAG compared **all 1,050,624 configured stimulus rows**, finding zero different raw signed 19-bit outputs; this is a sample-based equality check, not formal equivalence. `gate_cost.py` and full `eval.py --stimulus-file /home/guoliang/multiplier/stimulus.npy` independently verified the final assigned target: cost **953.2**, EVM **-57.65402447296011 dB**, slots **92**, MAE 0.2665812546282019, RMSE 0.3161830090231482, maximum absolute error 0.9140625, error rate 0.9884830348440545. SHA256: `3bb0e8e49bb8c01fdd0d8bbbc8c0cf6983fe8b698a1ed8b27eb745b11a074ac5`.

The delivered objectives [953.2, -57.65402447296011, 92] are nondominated by all 15 archive entries; importantly, although cost beats archived minimum 958.2, EVM remains a distinct trade-off. The construction-time gate factoring is the only changed implementation behavior. AST inspection confirmed no `_optimize_boolean_graph`, no completed-circuit reconstruction, no Circuit instantiation, and no replacement of `self.nodes`/`input_ids`; the sole `output_ids` assignment is the original output assembly method. Trial artifacts and scripts remain exclusively in this experiment directory.
