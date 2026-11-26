# Deep optimization gate-cleanup record

Frozen parent and heuristic handoff: identical source, validated 19-bit four-input circuit. Full configured stimulus: 1,050,624 samples from `/home/guoliang/multiplier/stimulus.npy`.

| Complete circuit | Weighted gate cost | Pre-compression slots | EVM dB | Bias (reference minus raw, real units) | RMSE | Maximum error |
|---|---:|---:|---:|---:|---:|---:|
| Frozen parent / delivered | 996.8 | 92 | -57.99331559074916 | 0.27374534532573025 | 0.30407027879248544 | 0.796875 |

Heuristic search in this local stage: `shared_sign_trial.py` algebraically replaced the step-1..3 Booth sign guard with a conditional selector identity; complete weighted cost stayed 996.8 (92 slots). `carry_trial.py` substituted an exact four-gate majority carry identity at masked output bit five; complete weighted cost stayed 996.8 (92 slots). `screen_scheduling.py` tested 45 bounded single-column full-adder input permutations; all had the same 996.8 weighted cost and 92 slots; 15 constant-first column schedules likewise did not change cost. These trials offered no strictly better weighted cost or slot count; no changed trial was retained or claimed as verified full-stimulus improvement. The original parent was restored, byte-for-byte, rather than delivering an unmeasured change.

Final delivery was re-run synchronously with `gate_cost.py` and `eval.py --stimulus-file /home/guoliang/multiplier/stimulus.npy`: 996.8 cost, 92 slots, -57.99331559074916 dB EVM (strictly below -57.6), 0.2590682938782095 MAE, 0.30407027879248544 RMSE, 0.796875 maximum error, 0.27374534532573025 raw signed bias. The source was compared byte-for-byte with the immutable parent. It has no post-build graph optimizer, graph replay, or assignment replacing `self.nodes` or `self.input_ids`; its sole `self.output_ids` assignment is the genuine output-stage assembly from its locally constructed output bits.
