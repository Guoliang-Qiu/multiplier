# Local gate-cleanup verification

Configured external stimulus: `/home/guoliang/multiplier/stimulus.npy`; official `gate_cost.py` and `eval.py --stimulus-file` run synchronously on each listed source. Cost is weighted and counts only output-reachable gates. Slot count includes the explicit ZERO substitution and compensation constants.

| Trial | Change | Cost | EVM dB | Slots | Bias (raw reference minus circuit, real units) | RMSE | Max absolute error | Decision |
|---|---|---:|---:|---:|---:|---:|---:|---|
| frozen parent / heuristic handoff | unchanged | 963.2 | -57.83461265306508 | 93 | 0.2853194193998043 | 0.309677119860418 | 0.875 | restore |
| trial_selector.py | native selector at sign-step bit 2 | 967.2 | -57.83461265306508 | 93 | 0.2853194193998043 | 0.309677119860418 | 0.875 | worse cost |
| trial_majority.py | alternate exact local majority factoring | 963.2 | -57.83461265306508 | 93 | 0.2853194193998043 | 0.309677119860418 | 0.875 | no improvement |
| trial_mux.py | native XOR for bounded sign selectors | 1005.2 | -57.83461265306508 | 93 | 0.2853194193998043 | 0.309677119860418 | 0.875 | worse cost |
| trial_carry.py | approximate column-four majority carry | 961.2 | -57.77683839793965 | 93 | 0.2618428949724164 | 0.31174380503516685 | 0.875 | archive-dominated |
| trial_col3.py | approximate column-three compressor carry | 963.2 | -57.83461265306508 | 93 | 0.2853194193998043 | 0.309677119860418 | 0.875 | no improvement |

All listed circuits meet strict -57.6 dB limit, but the only lower-cost trial, `trial_carry.py`, is dominated on all three objectives by the archived `[960.2, -57.84158629896105, 92]` entry. Parent and heuristic handoff are byte-identical at start. Accordingly restore the verified original parent rather than deliver a dominated trial. Equal official EVM does not establish raw-output equivalence; no equivalence claim or formal proof is made for the exact majority rewrite.

Tap2 shared library checked at `/home/guoliang/open_question_solver/tools/circuit_kit/circuit/multiplier/tap2_9bit_multiplier.py`; native MUX_XOR remains allowed and unexpanded. No global Boolean optimizer, completed-DAG replay, or replacement of `self.nodes`/`input_ids`/`output_ids` with an external circuit has been added.
