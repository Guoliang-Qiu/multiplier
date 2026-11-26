"""Read-only instrumentation of both generation-three parents before compression."""
from __future__ import annotations
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path('/home/guoliang/multiplier')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / 'open_question_solver'))
PARENTS = (
    ROOT / 'generations/3/candidate_g0003_-57.898558_992.8_92.py',
    ROOT / 'generations/3/candidate_g0003_-57.616688_963.2_90.py',
)

def inspect(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    class Snapshot(module.Candidate):
        def _compress_columns(self):
            self.before = tuple(tuple(bucket) for bucket in self._columns)
            return super()._compress_columns()
    candidate = Snapshot()
    circuit = candidate._build_circuit()
    circuit.validate()
    columns = candidate.before
    return {
        'parent': str(path),
        'reported_partial_product_count': circuit.partial_product_count,
        'observed_slot_count': sum(map(len, columns)),
        'columns': [
            {'column': index, 'slots': [
                {'position': position, 'node': node,
                 'kind': circuit.nodes[node].kind,
                 'inputs': list(circuit.nodes[node].inputs)}
                for position, node in enumerate(bucket)
            ]} for index, bucket in enumerate(columns) if bucket
        ],
    }

if __name__ == '__main__':
    print(json.dumps([inspect(path, f'inspected_parent_{index}')
                      for index, path in enumerate(PARENTS)], indent=2))
