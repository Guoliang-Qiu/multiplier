"""Deterministic, synchronous 30-minute wide deletion / compensation experiment.

Run: python experiments/6/candidate_g0006_0006/search.py
All generated sources, workload subsets, metrics and the manifest remain alongside
this driver.  Never modifies parent.py or the assigned candidate.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]  # repository containing eval.py and stimulus.npy
PARENT = HERE / 'parent.py'
OUT = HERE / 'wide_search'
LIMIT_SECONDS = 1800.0
MAX_TRIALS = 80
SEED = 60006
START = time.monotonic()  # deadline begins at driver startup, not after setup
DEADLINE = START + LIMIT_SECONDS
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(os.environ.get('OPEN_QUESTION_SOLVER_ROOT', ROOT.parent / 'open_question_solver')).resolve()))
from tools.circuit_kit.circuit.simulation import _simulate_packed_values
import eval as official_eval


def remaining():
    return max(0.0, DEADLINE - time.monotonic())


def save_json(path, object_):
    path.write_text(json.dumps(object_, sort_keys=True, indent=2, allow_nan=True) + '\n')


def module_at(path):
    spec = importlib.util.spec_from_file_location('wide_trial_' + hashlib.sha1(str(path).encode()).hexdigest()[:12], path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def run_official(script, source, stimulus=None):
    command = [sys.executable, str(ROOT / script), str(source)]
    if stimulus is not None:
        command += ['--stimulus-file', str(stimulus)]
    proc = subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                          timeout=max(0.1, remaining() - 2))
    if proc.returncode:
        raise RuntimeError(f'{script}: exit {proc.returncode}: {proc.stderr[-3000:]}')
    return json.loads(proc.stdout.strip().splitlines()[-1])


def frontier(entries):
    good = [x for x in entries if 'gate_cost' in x and 'evm_db' in x and math.isfinite(x['evm_db'])]
    return [x for x in good if not any(
        y is not x and y['gate_cost'] <= x['gate_cost'] and y['evm_db'] <= x['evm_db']
        and y.get('partial_product_count', float('inf')) <= x.get('partial_product_count', float('inf'))
        and (y['gate_cost'] < x['gate_cost'] or y['evm_db'] < x['evm_db']
             or y.get('partial_product_count', float('inf')) < x.get('partial_product_count', float('inf')))
        for y in good)]


def main():
    rng = random.Random(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    original = PARENT.read_text()
    begin = original.index('    def _product_columns(self, a, b, c, d, zero, one):')
    end = original.index('\ndef build_circuit():', begin)
    body = original[begin:end]
    assert body.count('        return columns') == 1
    stem = body.replace('        return columns', '{extra}        return columns')
    source_hash = hashlib.sha256(original.encode()).hexdigest()
    manifest = dict(seed=SEED, parent=str(PARENT), parent_sha256=source_hash,
                    deadline_seconds=LIMIT_SECONDS, max_trials=MAX_TRIALS,
                    started_wall=time.strftime('%Y-%m-%dT%H:%M:%S%z'), trials=[],
                    subsets={}, proxy='weighted original slot deletion plus retained-signal predicates; rounded output and raw MSE')

    def checkpoint():
        manifest['elapsed_seconds'] = round(time.monotonic() - START, 3)
        manifest['remaining_seconds'] = round(remaining(), 3)
        manifest['trial_count'] = len(manifest['trials'])
        manifest['validation_pareto'] = [t['name'] for t in frontier([
            dict(name=t['name'], gate_cost=t['gate_cost'], evm_db=t['validation']['evm_db'],
                 partial_product_count=t['partial_product_count'])
            for t in manifest['trials'] if 'validation' in t])]
        save_json(OUT / 'manifest.json', manifest)

    try:
        samples = np.load(ROOT / 'stimulus.npy', allow_pickle=False, mmap_mode='r')
        assert samples.ndim == 2 and samples.shape[1] == 4
        # Stratify across the entire fixed stimulus, not its first contiguous cases.
        perm = np.random.default_rng(SEED).permutation(len(samples))
        n_broad = min(1536, len(samples) // 3)
        n_valid = min(3072, len(samples) - n_broad)
        if n_broad < 64 or n_valid < 64:
            raise ValueError('stimulus.npy too short for disjoint broad / validation subsets')
        broad = np.array(samples[perm[:n_broad]], copy=True)
        valid = np.array(samples[perm[n_broad:n_broad+n_valid]], copy=True)
        broad_path, valid_path = OUT / 'broad.npy', OUT / 'validation.npy'
        np.save(broad_path, broad)
        np.save(valid_path, valid)
        manifest['subsets'] = dict(stimulus=str(ROOT / 'stimulus.npy'), total=int(len(samples)),
                                   broad=int(n_broad), validation=int(n_valid), disjoint=True,
                                   broad_file=str(broad_path), validation_file=str(valid_path))
        checkpoint()
        parent_mod = module_at(PARENT)
        class Inspect(parent_mod.Candidate):
            def _compress_columns(self):
                self.original_slots = [list(col) for col in self._columns]
                super()._compress_columns()
        base = Inspect()._build_circuit()
        base.validate()
        slots = base.original_slots
        # Signed full-precision reference and the *actual* original circuit output.
        target = (broad[:, 0].astype(np.int64) * broad[:, 1] +
                  broad[:, 2].astype(np.int64) * broad[:, 3]).astype(np.float64)
        base_raw = np.asarray(base.simulate_many(broad.tolist()), dtype=np.float64)
        base_cost = base.gatecost().total
        manifest['baseline'] = dict(gate_cost=base_cost,
                                    broad=official_eval._tap2_metrics(base_raw.tolist(), *broad.astype(np.int64).T))
        checkpoint()

        # Read original precompression slot values directly from the packed simulator.
        # Slots are keyed by original (column, position), never by node id: a single
        # node may occur in several slots and deletion must remove just one occurrence.
        eligible = [(col, i) for col in range(5, min(11, len(slots)))
                    for i, node in enumerate(slots[col]) if node != base._zero and node != base._one]
        if len(eligible) < 8:
            raise RuntimeError('insufficient nonconstant slots for wide deletion')
        retained = [(col, i) for col in range(5, min(11, len(slots)))
                    for i, node in enumerate(slots[col]) if node not in (base._zero, base._one)]
        nodes = {slots[col][i] for col, i in eligible + retained}
        bits = {}
        for col, i in eligible + retained:
            bits[(col, i)] = np.zeros(n_broad, dtype=np.uint8)
        for start in range(0, n_broad, 64):
            block = broad[start:start+64].tolist()
            values = _simulate_packed_values(base, block, input_width=9)
            for key, arr in bits.items():
                packed = values[slots[key[0]][key[1]]]
                arr[start:start+len(block)] = np.fromiter(((packed >> j) & 1 for j in range(len(block))),
                                                          dtype=np.uint8, count=len(block))
        # Operand bit predicates are cheap retained inputs; selected slot predicates
        # exploit the gates that remain in the precompression product DAG.
        inputs = {f'{name}{k}': ((broad[:, j].astype(np.int64) >> k) & 1).astype(np.uint8)
                  for j, name in enumerate('abcd') for k in range(0, 8)}
        features = []
        for col, i in retained:
            features.append((('slot', col, i), bits[(col, i)], f'columns[{col}][{{index}}]', 0))
        for name, val in inputs.items():
            features.append((('input', name), val, f'{name[0]}[{name[1:]}]', 0))
        # Include pairwise 2-input predicates on retained inputs, not just constants.
        for x, y in (('a0','b0'), ('c0','d0'), ('a1','b1'), ('c1','d1'),
                     ('a2','b1'), ('c2','d1'), ('a3','b0'), ('c3','d0'),
                     ('a4','b1'), ('c4','d1'), ('a0','a1'), ('c0','c1'),
                     ('b0','b1'), ('d0','d1'), ('a2','c2'), ('b2','d2')):
            features.append((('and',x,y), inputs[x] & inputs[y],
                             f'self._and({x[0]}[{x[1:]}], {y[0]}[{y[1:]}])', 1))
        # Scalar objective gives MSE/rounding priority while rewarding gate savings;
        # actual selection below uses nondominated cost/EVM rather than this scalar.
        weight = {key: bits[key].astype(np.float64) * (1 << key[0]) for key in eligible}
        def score(delta):
            raw = base_raw + delta
            err = target - raw
            rounded = target / 128.0 - np.floor(raw / 128.0 + 0.5)
            return float(np.mean((err / 128.0) ** 2) + 0.5 * np.mean(rounded ** 2))
        zero = np.zeros(n_broad, dtype=np.float64)
        beam = [((), (), zero, score(zero))]
        proposals = []
        # Seeded beam/hillclimb: wide deletions up to sixteen distinct positions;
        # greedy predicate restoration stops at eight appended compensations.
        for depth in range(1, 17):
            if remaining() < 90:
                break
            next_beam = []
            for deletions, comps, delta, _ in beam:
                choices = [key for key in eligible if key not in deletions]
                rng.shuffle(choices)
                choices = choices[:min(8, len(choices))]
                for key in choices:
                    if depth >= 3 and key[0] == deletions[-1][0] == deletions[-2][0]:
                        continue
                    candidate_delta = delta - weight[key]
                    best = (score(candidate_delta), None, candidate_delta)
                    # Restore weighted approximate output with signals in nearby
                    # columns, allowing both cross-column carry and local masks.
                    if len(comps) < 8:
                        for col in range(max(5, key[0]-2), min(12, key[0]+3)):
                            power = float(1 << col)
                            for feature_id, values, _, _ in features:
                                if feature_id[0] == 'slot' and feature_id[1:] in (*deletions, key):
                                    continue
                                trial_delta = candidate_delta + power * values
                                quality = score(trial_delta)
                                if quality < best[0]:
                                    best = (quality, (col, feature_id), trial_delta)
                    new_comp = comps + ((best[1],) if best[1] is not None else ())
                    new_del = tuple(sorted(deletions + (key,)))
                    if len(new_comp) <= 8:
                        next_beam.append((new_del, new_comp, best[2], best[0]))
            next_beam.sort(key=lambda p: (p[3] - 0.0004 * len(p[0]), p[0], p[1]))
            unique = {}
            for item in next_beam:
                unique.setdefault((item[0], item[1]), item)
            beam = list(unique.values())[:6]
            proposals.extend(beam[:4])
            checkpoint()
        # Greedy proxy exploration plus seeded broad random hillclimb restarts.
        for restart in range(20):
            if remaining() < 90:
                break
            deletion = tuple(sorted(rng.sample(eligible, min(len(eligible), rng.randint(8, 24)))))
            delta = -sum((weight[key] for key in deletion), zero)
            comps = ()
            for key in deletion[:min(8, len(deletion))]:
                picks = [(col, fid, vals) for col in range(max(5,key[0]-1), min(12,key[0]+2))
                         for fid, vals, _, _ in features
                         if not (fid[0] == 'slot' and fid[1:] in deletion)]
                rng.shuffle(picks)
                trial = min(((score(delta + float(1 << col) * vals.astype(np.float64)), col, fid, vals)
                             for col, fid, vals in picks[:100]), key=lambda x:x[0], default=None)
                if trial is not None and trial[0] < score(delta):
                    delta = delta + float(1 << trial[1]) * trial[3].astype(np.float64)
                    comps += ((trial[1],trial[2]),)
            proposals.append((deletion, comps, delta, score(delta)))
        proposals.sort(key=lambda p:(p[3] - 0.0004 * len(p[0]), -len(p[0]), p[0], p[1]))
        feature_map = {fid:(expr, cost) for fid, _, expr, cost in features}
        seen = set()
        for deletion, comps, _, proxy in proposals:
            if len(manifest['trials']) >= MAX_TRIALS or remaining() < 65:
                break
            if (deletion, comps) in seen or any(fid[0] == 'slot' and fid[1:] in deletion
                                                 for _, fid in comps):
                continue
            seen.add((deletion, comps))
            # Original positions deleted in descending order within each column.
            lines = ['        # Timed-search mutations; other circuit stages are unchanged.']
            for col, idx in sorted(deletion, reverse=True):
                lines.append(f'        del columns[{col}][{idx}]')
            for col, fid in comps:
                expr, _ = feature_map[fid]
                if fid[0] == 'slot':
                    old_col, old_idx = fid[1:]
                    shifted = old_idx - sum(dc == old_col and di < old_idx for dc, di in deletion)
                    expr = expr.format(index=shifted)
                lines.append(f'        columns[{col}].append({expr})')
            extra = '\n'.join(lines) + '\n'
            source = original[:begin] + stem.format(extra=extra) + original[end:]
            assert source[:begin] == original[:begin] and source[source.index('\ndef build_circuit():'):] == original[end:]
            name = f'trial_{len(manifest["trials"]):03d}'
            trialdir = OUT / name
            trialdir.mkdir(exist_ok=True)
            trialsource = trialdir / 'candidate.py'
            trialsource.write_text(source)
            record = dict(name=name, source=str(trialsource), deleted=list(map(list,deletion)),
                          compensation=[dict(column=col, predicate=list(fid)) for col,fid in comps],
                          proxy_score=proxy)
            manifest['trials'].append(record)
            try:
                mod = module_at(trialsource)
                circuit = mod.build_circuit()
                circuit.validate()
                cost = circuit.gatecost()
                record['gate_cost'] = cost.total
                record['gate_counts'] = cost.counts
                record['partial_product_count'] = circuit.partial_product_count
                raw = circuit.simulate_many(broad.tolist())
                record['broad'] = official_eval._tap2_metrics(raw, *broad.astype(np.int64).T)
                # Holdout is disjoint and determines Pareto finalist eligibility.
                if remaining() > 45:
                    raw_valid = circuit.simulate_many(valid.tolist())
                    record['validation'] = official_eval._tap2_metrics(raw_valid, *valid.astype(np.int64).T)
            except Exception:
                record['error'] = traceback.format_exc()[-3500:]
            save_json(trialdir / 'metrics.json', record)
            checkpoint()
            print(f'{name}: delete={len(deletion)} compensate={len(comps)} '
                  f'cost={record.get("gate_cost")} evm={record.get("validation",{}).get("evm_db")}', flush=True)
        # Evaluate the nondominated validation candidates on the complete official
        # workload; leave enough time to write the manifest on deadline/timeout.
        pareto = frontier([dict(name=t['name'], gate_cost=t['gate_cost'],
                                evm_db=t['validation']['evm_db'],
                                partial_product_count=t['partial_product_count'])
                           for t in manifest['trials'] if 'validation' in t])
        finalists = sorted(pareto, key=lambda x:(x['gate_cost'],x['evm_db']))
        manifest['finalists'] = [x['name'] for x in finalists]
        checkpoint()
        for item in finalists:
            if remaining() < 20:
                break
            record = next(t for t in manifest['trials'] if t['name'] == item['name'])
            try:
                record['official_full_eval'] = run_official('eval.py', record['source'], ROOT / 'stimulus.npy')
                record['official_gate_cost'] = run_official('gate_cost.py', record['source'])
            except Exception:
                record['official_error'] = traceback.format_exc()[-3500:]
            save_json(OUT / record['name'] / 'metrics.json', record)
            checkpoint()
        manifest['full_pareto'] = [x['name'] for x in frontier([
            dict(name=t['name'], gate_cost=t['official_gate_cost']['gate_cost'],
                 evm_db=t['official_full_eval']['evm_db'],
                 partial_product_count=t['official_gate_cost']['partial_product_count'])
            for t in manifest['trials'] if 'official_full_eval' in t and 'official_gate_cost' in t])]
    except Exception:
        manifest['driver_error'] = traceback.format_exc()
        raise
    finally:
        checkpoint()
        print(json.dumps(dict(elapsed_seconds=manifest['elapsed_seconds'],
                              remaining_seconds=manifest['remaining_seconds'],
                              trials=manifest['trial_count'],
                              validation_pareto=manifest['validation_pareto'],
                              full_pareto=manifest.get('full_pareto', []),
                              manifest=str(OUT / 'manifest.json')), sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
