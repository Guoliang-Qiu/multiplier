# Deep optimization: verified no-improvement outcome

External full stimulus: `/home/guoliang/multiplier/stimulus.npy` (1,050,624 cases). Shared tap2 API checked: MUX_XOR(a,b,c,d,e), cost 4.8; library local absorption and adders reused. Frozen heuristic handoff, original parent, and assigned delivery source were byte-identical (SHA256 e717fd8392c5614416c8deec6ab5a7436cd766e36b46e0a4e06aa60f704cad48). No partial-product deletion/layout search was restarted.

| Trial | Weighted cost | Pre-compression slots | Full EVM dB | Bias | RMSE | Maximum absolute error | Decision |
|---|---:|---:|---:|---:|---:|---:|---|
| Original parent / handoff / final | 986.2 | 92 | -57.90019115841574 | +0.2191387496264125 | 0.30734786025452343 | 0.796875 | Retained: archive member |
| Exact majority (local alternative three-gate carry) | 986.2 | 92 | -57.90019115841574 | +0.2191387496264125 | 0.30734786025452343 | 0.796875 | No improvement |
| Low-output bit 4 set to ONE | 986.2 | 92 | -57.90019115841574 | +0.0941387496264125 | 0.30734786025452343 | 0.796875 | No objective improvement |
| Low-output bit 5 set to ONE | 986.2 | 92 | -57.90019115841574 | -0.030861250373587504 | 0.30734786025452343 | 0.796875 | No objective improvement |
| Low-output bits 4 and 5 set to ONE | 986.2 | 92 | -57.90019115841574 | -0.1558612503735875 | 0.30734786025452343 | 0.796875 | No objective improvement |
| OR in output at retained bit 7 | 985.2 | 92 | -55.98087287295311 | +0.12574758399532088 | 0.3833505654596097 | 1.25 | Rejected: EVM threshold |
| OR through bit 8 | 985.2 | 92 | -55.98087287295311 | +0.12574758399532088 | 0.3833505654596097 | 1.25 | Rejected: EVM threshold |

Additional exact local carry decompositions (nine POS/SOP/pair variants) all cost 986.2 and 92 slots; four bounded output ripple XOR-cell variants cost 987.2, 989.2, 991.2, 989.2 with 92 slots, respectively. Their exact local Boolean identities or strictly increased costs supplied no eligible trade-off, so the full stimulus was not run for those non-promising trials. Changes to low six output bits cannot affect `floor(raw / 128 + 0.5)` here: no carry is introduced into bit 6, and the parent clears those bits. Accordingly the measured bias changes but all evaluator rounded-error objectives remain equal. The carry majority function was also checked by its exact Boolean identity, not inferred from sampled agreement alone; the full measured result agrees.

The final original parent has [986.2, -57.90019115841574, 92], which occurs in the existing Pareto archive; no trial produces a defensible non-dominated objective improvement. The final source was checked for absence of `_optimize_boolean_graph`, completed-DAG reconstruction, global graph replay, and replacement assignments to `self.nodes`, `self.input_ids`, or `self.output_ids` from another Circuit. Baseline equivalence here is byte identity, not merely equal EVM. Complete final verification used `gate_cost.py` and `eval.py --stimulus-file /home/guoliang/multiplier/stimulus.npy`.
