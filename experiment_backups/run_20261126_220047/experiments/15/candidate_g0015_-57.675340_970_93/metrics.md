# Candidate 0009 measured trade-offs

All EVM figures use `eval.py --stimulus-file /home/guoliang/multiplier/stimulus.npy`; costs and slot counts use `gate_cost.py` and are output-reachable weighted costs. A parent (970.2, -57.711989986, 91) retains shifted column-four G corrections; B parent (950.0, -57.675339523, 93) uses local low-column ZERO/ONE suppression and optimized carry. Both parents use MUX_XOR gates and therefore are not eligible for the requested AND/OR/XOR/NOT-only child. Their top-Booth selector factoring is shared.

| Trial | Cost | EVM dB | Pre-compression slots | Eligibility |
| --- | ---: | ---: | ---: | --- |
| A parent | 970.2 | -57.711989986 | 91 | Has MUX_XOR |
| B parent | 950.0 | -57.675339523 | 93 | Has MUX_XOR |
| A with B local common-factor + Booth-three-bit algebra | 958.2 | -57.711989986 | 91 | Has MUX_XOR; raw outputs equal A on all 1,050,624 supplied samples (sample check, not formal proof) |
| Primitive-only A with B factoring and Booth-three-bit sharing | 980 | -57.711989986 | 91 | Meets EVM and gate restriction |
| Primitive-only B without local Booth-three-bit factoring | 976 | -57.675339523 | 93 | Meets EVM and gate restriction |
| Primitive-only B with B Booth factoring (delivery) | 970 | -57.675339523 | 93 | Meets EVM and gate restriction |
| Primitive-only B, delete two col-4 slots (0,2) | 950 | -55.459641289 | 91 | Fails EVM |
| Primitive-only B, replace col-4 slot 2 with ZERO | 958 | -57.484118884 | 93 | Fails EVM |
| Primitive-only B, move bias from col 4 to col 5 | 964 | -57.102520801 | 93 | Fails EVM |
| Primitive-only B, restore suppressed G cell | 968 | -55.061650107 | 93 | Fails EVM |

Deep local trials screened compressor operand ordering, exact alternate full adders, top-digit selector rewrites, reduced low-bit adder outputs, shared G-expression factoring and removal, selective rounding constants, and partial-product truncation. Each low-cost behavioral change tested by full `eval.py` exceeded the strict EVM limit. Expanding the MUX_XOR operations into the existing partial-product XOR/AND/OR fabric preserved both parents' measured EVM but raised cost to 980 for A and 970 for B. The B backbone is selected for its lower compliant weighted cost, while retaining the shared high-digit factoring and targeted column-four bias; the incompatible shifted G schedule from A was not transplanted.

No whole-graph optimization/rebuild is performed. Compressed-column construction calls tap2 `_add3`; local carry-only compressor discards only an unobservable column-four sum. The delivered class imports and builds, uses only AND/OR/NOT plus four input buses and ZERO/ONE, and is independent of any experiment files.
