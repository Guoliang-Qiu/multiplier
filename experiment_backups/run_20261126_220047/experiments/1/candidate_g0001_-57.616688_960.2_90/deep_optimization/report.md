# Construction-time gate cleanup, candidate g0001_0001

Frozen parent and immutable heuristic handoff match the original assigned file: 963.2 weighted cost (AND 448, OR 397, XOR 1, MUX_XOR 24), EVM −57.61668813404249 dB, 90 precompression slots. The opening 984-cost docstring was stale. Full evaluator used `--stimulus-file /home/guoliang/multiplier/stimulus.npy` (1,050,624 cases).

| Structural comparison against target | Cost | EVM dB | Slots | Δ cost / Δ EVM / Δ slots |
|---|---:|---:|---:|---:|
| Target / archive `5afef687` (same as generation-1 0004) | 963.2 | −57.616688 | 90 | 0 / 0 / 0 |
| Archive cost-focused 954.2 variant | 954.2 | −57.723532 | 91 | −9 / −0.106844 / +1 |
| Archive `0c9538d` | 958.2 | −57.776113 | 93 | −5 / −0.159425 / +3 |
| Archive 91-slot variant | 965.2 | −57.652772 | 91 | +2 / −0.036084 / +1 |
| Generation-1 0002 (cut 4/3; FIFO compression; MUX_XOR bit 2) | 997.8 | −57.993316 | 93 | +34.6 / −0.376628 / +3 |
| Generation-1 0003 (cut 4/3; LIFO compression; source-bound G) | 994.8 | −57.898558 | 92 | +31.6 / −0.281870 / +2 |

Archived cost-focused designs have different deletion layouts; these cannot be transplanted as a gate-only rewrite. Current target already removes the output-unobserved column-18 ONE, retains the shared `_ha`, uses carry-only low-column compression, and already factors the Booth digit 1/2 MUX_XOR correction. Further standalone deletions were excluded: runtime EVM margin is only 0.016688 dB and deletion-layout search belongs to the earlier stage. The 91-slot report's local compensation-buffer removal motivated the compatible new combination with this target's 90-slot partial-product layout and exact top-row structure.

**Structural precondition:** after all selected deletions and compensation insertions, columns 4, 5, 6 each contain a single output-reachable `OR(signal, ZERO)` buffer introduced by `self.add` directly (nodes 726, 733, 734 in the original parent); the ZERO input is the actual shared constant. The local rewrite replaces these three weighted slot references with their underlying signals *after* numeric compensation observations have been captured. It preserves the initial construction schedule, column order, number of column slots, and compressor implementation; original dead buffers simply become output-unreachable. The other trial `direct_fold.py` instead changes the intermediate creation schedule using inherited `_or` and is **rejected**: compensation's numeric observations change meaning (180,265 raw mismatches, EVM −57.060284 dB, despite cost 960.2). The selected stage-local trial `buffer_fold.py` avoids that incompatibility; the source still contains old numeric references, which are a known stability limitation of future graph-changing transfers, not an invitation to replay or optimize the completed circuit.

**Staged measurements:** target 963.2 / −57.616688134 / 90. Selected local fold 960.2 / −57.616688134 / 90: output-reachable OR count 397→394, AND 448, XOR 1, MUX_XOR 24 unchanged. Deterministic external-stimulus subset (`[::257]`, 4,089 cases) had 0 raw mismatches. Complete external stimulus (1,050,624 cases) also had **0 raw 19-bit mismatches** against the frozen parent; this is sample equality, not a formal proof. Complete `gate_cost.py` and `eval.py` rerun against the assigned destination confirm weighted cost 960.2, EVM −57.61668813404249 dB, slots 90, MAE 0.2674444172582199, RMSE 0.3175450484969813, max absolute error 0.9765625, error rate 0.9884830348440545, and error cases 1,038,524.

Archive-wide Pareto comparison (15 archive records): no record dominates [960.2, −57.61668813404249, 90]. The cheaper 958.2 candidate has 93 slots; the archive 90-slot candidate has cost 963.2. This is an eligible new 90-slot cost improvement of 3.0, without EVM change. No completed-DAG reconstruction, post-build Boolean optimizer, circuit replay, self.nodes assignment, or global CSE was added.
