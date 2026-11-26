"""Reproducible subset screening on the configured external stimulus."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

from eval import _tap2_metrics, load_stimulus

STIMULUS = Path('/home/guoliang/multiplier/stimulus.npy')


def load(path):
    spec = importlib.util.spec_from_file_location('trial', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('--freeze', type=Path)
    args = parser.parse_args()
    samples = load_stimulus(STIMULUS, num_inputs=4)
    circuit = load(args.source).build_circuit()
    circuit.validate()
    subset = samples[::128]
    raws = circuit.simulate_many(subset.tolist())
    result = _tap2_metrics(raws, *subset.T)
    result['gate_cost'] = circuit.gatecost().total
    result['partial_product_count'] = circuit.partial_product_count
    if args.freeze:
        all_raws = circuit.simulate_many(samples.tolist())
        np.save(args.freeze, np.asarray(all_raws, dtype=np.int32))
        result['full'] = _tap2_metrics(all_raws, *samples.T)
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
