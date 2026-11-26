"""Eight deterministic conditional-mean observation-compensation trials."""
import json
import pathlib
import subprocess
import sys
import time
import numpy as np
import search

HERE = pathlib.Path(__file__).resolve().parent


def main():
    manifest_path = HERE / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    deadline = manifest['clock']['deadline']
    module = search.load(HERE / 'parent.py', 'focused_parent')
    class Capture(module.Candidate):
        def _compress_columns(self):
            self.saved = [x[:] for x in self._columns]
            super()._compress_columns()
    parent = Capture()._build_circuit()
    columns = parent.saved
    samples = np.load(search.STIMULUS, allow_pickle=False)[::512][:2048]
    signals = search.slot_data(parent, samples, columns)
    pre = np.array(parent.simulate_many(samples.tolist()), dtype=np.int64)
    ref = (samples[:, 0] * samples[:, 1] + samples[:, 2] * samples[:, 3]).astype(float) / 128
    population = manifest['population']
    # Deleting a low-bit partial product and replacing it with a retained
    # observation (possibly negated) retains only the observation's shared cone.
    targets = [(4, 4), (4, 5), (4, 2), (4, 3), (4, 0), (5, 2), (5, 5), (10, 9)]
    for deletion in targets:
        if time.monotonic() + 65 >= deadline:
            break
        col, pos = deletion
        old = signals[columns[col][pos]].astype(np.int64)
        obs = []
        for c in range(4, 11):
            for p, node in enumerate(columns[c]):
                if (c, p) == deletion or node == parent._one:
                    continue
                obs.append((f'watch_{c}_{p}', signals[node].astype(np.int64), f'cols[{c}][{p}]'))
        for i, node in enumerate(parent.input_ids):
            vals = ((samples[:, i // 9] >> (i % 9)) & 1).astype(np.int64)
            obs.append((f'input_{i}', vals, f'self.input_ids[{i}]'))
        scored = []
        for label, vals, expr in obs:
            for invert in (False, True):
                v = 1 - vals if invert else vals
                approx = pre + (v - old) * (1 << col)
                error = ref - np.floor(approx / 128 + .5)
                score = np.mean(error * error) + (0.000015 if invert else 0)
                scored.append((score, label, expr, invert))
        scored.sort()
        print('FEATURE', deletion, scored[:3], flush=True)
        score, label, expr, invert = scored[0]
        number = len(manifest['trials'])
        trial_dir = HERE / 'trials' / f'{number:03d}'
        trial_dir.mkdir(parents=True, exist_ok=True)
        base = (HERE / 'parent.py').read_text()
        anchor = '        cols[4][1] = self._or(selected, two)\n        return cols'
        program = f'        # Retained observation {label} models original slot {deletion}.\n'
        if label.startswith('watch_'):
            program += f'        observation = {expr}\n'
        else:
            program += f'        observation = {expr}\n'
        program += f'        del cols[{col}][{pos}]\n'
        program += f'        cols[{col}].append(' + ('self._not(observation)' if invert else 'observation') + ')\n'
        path = trial_dir / 'candidate.py'
        path.write_text(base.replace(anchor, '        cols[4][1] = self._or(selected, two)\n' + program + '        return cols'))
        record = {'id': number, 'deleted_original_slots': [deletion],
                  'observation': label, 'compensation': [(col, ('NOT ' if invert else '') + label)],
                  'proxy': float(score), 'seed': search.SEED, 'screen_cases': len(samples)}
        try:
            circ = search.load(path, f'focused_{number}').build_circuit()
            circ.validate()
            record['gate_cost'] = circ.gatecost().total
            record['partial_product_count'] = circ.partial_product_count
            record['screen'] = search.metrics(circ.simulate_many(samples.tolist()), samples)
            if record['screen']['evm_db'] < -57.0 and time.monotonic() + 60 < deadline:
                command = [sys.executable, str(search.ROOT / 'eval.py'), str(path),
                           '--stimulus-file', str(search.STIMULUS)]
                out = subprocess.run(command, cwd=search.ROOT, capture_output=True, text=True, timeout=55)
                if out.returncode:
                    record['eval_error'] = out.stderr
                else:
                    record['full'] = json.loads(out.stdout)
                    objective = (record['gate_cost'], record['full']['evm_db'], record['partial_product_count'])
                    record['objectives'] = objective
                    if objective[1] < -57.6 and not any(all(x <= y for x, y in zip(p, objective)) for p in population):
                        current = manifest['selected']
                        if current is None or objective[0] < manifest['trials'][current]['gate_cost']:
                            manifest['selected'] = number
        except Exception as exc:
            record['error'] = repr(exc)
        manifest['trials'].append(record)
        (trial_dir / 'result.json').write_text(json.dumps(record, indent=2) + '\n')
        manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
        print('FOCUSED', number, 'cost', record.get('gate_cost'), 'screen', record.get('screen', {}).get('evm_db'),
              'full', record.get('full', {}).get('evm_db'), flush=True)
    manifest['end_monotonic'] = time.monotonic()
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()
