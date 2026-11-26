# Construction-time optimization report

Target `generations/2/candidate_g0002_0000.py`; immutable handoff and parent were identical. All screens used deterministic rows `stimulus.npy[::4096]`; complete checks used all 1,050,624 configured rows. Gate cost counts only output-reachable gates.

| Structural lineage / local delta | Weighted cost | EVM (dB) | Slots |
|---|---:|---:|---:|
| Original parent / archive d10e8d2e, numeric compensation IDs | 969.2 | -57.841586299 | 92 |
| Archive 095977f9, shared-selector factoring plus differing correction | 963.2 | -57.815179869 | 92 |
| Archive 3bb0e8e, further changed correction/deletion | 953.2 | -57.654024 | 92 |
| Archive 0c9538d, Booth guard/deletion differences | 958.2 | -57.776113 | 93 |
| Archive 943f34ba, alternative compensation and side mask | 965.2 | -57.652772 | 91 |
| Archive e30bcefb, alternative compression/output carry-only | 996.8 | -57.993316 | 92 |
| Semantic compensation signals only (trial) | 968.2 | -57.841586299 (same raw subset) | 92 |
| Semantic capture + OR common-factor motif (retained) | **960.2** | **-57.841586299** | **92** |

Original numeric signals 119 and 110 are respectively local Booth-selector cone `((~(b3 & (b1|b2))) & (b3 | (b1&b2)))` and `b1 XOR b2`, where XOR uses the existing candidate's `_xor` construction. The source captures these by semantic bus references; the output-dead `OR(g, ZERO)` buffer is omitted (tap2's local constant fold would return `g`). This also removes scheduling sensitivity before motif transfer. Standalone subset: semantic-only 968.2 gates, zero mismatches on 257 sampled configured rows. Retained OR factoring additionally reduces 8 gates (4 AND and 4 OR), zero subset raw mismatches, with reachability measured on the complete DAG. AND-only factoring was neutral (968.2); both-direction factoring tied OR-only (960.2). Shared-operand factoring is a construction-time rewrite for two immediate AND children of an OR; the library only folds constants, complement pairs, elementary absorption and hash-consing, so it does not already implement this local factor. It is confined to `_gate`, without post-build graph rewriting. The interaction is essential: factoring before hard-coded numeric signal lookup would alter observations, whereas semantic capture stabilizes the observation cone. Full run: 960.2 cost, 92 slots, EVM -57.84158629896105; **zero mismatched raw 19-bit outputs over 1,050,624 configured stimuli** (sample-based, not a formal proof). Original full EVM -57.84158629896105. The output-reachable cost falls by 9 gates total; no duplicated-cone penalty.

Incompatible or rejected motifs: FIFO-dependent low-column carry-only changes do not match this LIFO layout; archive guard alternatives alter the correction/layout and cannot be assumed exact; alternate deletion layouts are prohibited here; global post-build optimization is excluded. The retained candidate is not dominated by any of the 16 archive entries and dominates archive 095977f9, d10e8d2e and abfa11ae in all three objectives (strictly in at least one). Its cost and EVM combination was not present in the archive; unlike archive 095977f9, the exact semantic capture avoids an EVM penalty. Full metrics are in `final_cost.json`, `final_eval.json`, and `raw_check.json`; variant screening is in `screen_results.jsonl`.
