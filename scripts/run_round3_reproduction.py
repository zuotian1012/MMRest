"""Reproduce one frozen round3 train/dev run with explicit inputs and a fresh output.

Run sequentially. This entry never reads the sealed test split or resumes from a
best inference checkpoint. Internal-split results are descriptive robustness.
"""
import argparse
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2), encoding='utf8')


def selected_metrics(run):
    import numpy as np
    import torch
    result = json.loads((run / 'result.json').read_text())
    saved = torch.load(run / 'best.validation-predictions.pt', map_location='cpu', weights_only=False)
    assert saved['epoch'] == result['metrics']['best_epoch']
    assert result['stats']['test_batches'] == 0
    prediction = saved['predictions'].numpy().reshape(-1)
    truth = saved['truths'].numpy().reshape(-1)
    metrics = {'mae': result['metrics']['mae'], 'best_epoch': saved['epoch'],
               'samples': len(truth), 'corr': float(np.corrcoef(prediction, truth)[0, 1])}
    for levels in [5, 7]:
        limit = (levels - 1) // 2
        metrics['acc' + str(levels)] = float(np.mean(
            np.round(np.clip(prediction, -limit, limit)) == np.round(np.clip(truth, -limit, limit))))
    return metrics


def execute(command, log, timeout, env, on_start=None):
    with log.open('w', encoding='utf8') as output:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT)
        if on_start is not None:
            on_start(process.pid)
        try:
            return process.wait(timeout=timeout), process.pid
        except subprocess.TimeoutExpired:
            if os.name == 'nt':
                subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'], capture_output=True)
            else:
                process.kill()
            process.wait()
            return -9, process.pid


def main():
    variants = sorted(p.stem[len('mosi_round3_'):]
                      for p in (ROOT / 'experiments').glob('mosi_round3_*.json'))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', choices=variants, required=True)
    parser.add_argument('--seed', type=int, default=40401)
    parser.add_argument('--protocol', choices=['screen', 'confirm'], default='confirm')
    parser.add_argument('--split', choices=['official', 'internal'], default='official')
    parser.add_argument('--data-path', type=Path, required=True, help='Dataset root containing MOSI/train.pkl and MOSI/dev.pkl')
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--print-only', action='store_true', help='Print command only; does not validate inputs or run a model')
    args = parser.parse_args()
    run = Path(os.path.abspath(args.run_dir)).resolve()
    config = json.loads((ROOT / 'experiments' / ('mosi_round3_' + args.variant + '.json')).read_text())
    epochs = 60 if args.protocol == 'screen' else 200
    config.update(seed=args.seed, num_epochs=epochs, patience=epochs, run_dir=str(run),
                  data_path=str(Path(os.path.abspath(args.data_path)).resolve()))
    assert config['skip_test'] and config['batch_size'] == 64 and config['selection_rule'] == 'validation'
    command = [sys.executable, '-u', str(ROOT / 'src/main.py')]
    for key, value in config.items():
        command += ['--' + key, str(value)]
    if args.print_only:
        print(subprocess.list2cmdline(command))
        return
    launcher, log = Path(str(run) + '.launcher.json'), Path(str(run) + '.console.log')
    assert not any(p.exists() for p in [run, launcher, log]), 'Use a fresh output; existing attempts are preserved'
    manifest = json.loads((ROOT / 'reports/round3/data_fingerprints.json').read_text())
    data_hashes = {name: digest(Path(config['data_path']) / 'MOSI' / name) for name in ['train.pkl', 'dev.pkl']}
    assert data_hashes == manifest[args.split]['sha256'], 'Input data do not match the chosen frozen split'
    pretrained_hashes = {name: digest(ROOT / 'pretrained/bert-base-uncased' / name) for name in manifest['pretrained']}
    assert pretrained_hashes == manifest['pretrained'], 'BERT/tokenizer inputs differ from the frozen start'
    assert shutil.disk_usage(run.anchor).free > 2 * 1024 ** 3, 'Need 2 GiB for checkpoint and atomic replacement'
    run.parent.mkdir(parents=True, exist_ok=True)
    hashes = {str(path.relative_to(ROOT)): digest(path) for path in sorted((ROOT / 'src').rglob('*.py'))}
    counts = {name + '.pkl': count for name, count in manifest[args.split]['counts'].items()}
    row = {'id': run.name, 'kind': 'reproduction', 'variant': args.variant, 'seed': args.seed,
           'status': 'running', 'command': command, 'config': config, 'split': args.split,
           'planned_epochs': epochs, 'planned_main_steps': epochs * ((counts['train.pkl'] + 63) // 64),
           'data_counts': counts, 'source_hashes': hashes,
           'candidate_version': hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
           'data_hashes': data_hashes, 'pretrained_hashes': pretrained_hashes,
           'started_at': datetime.datetime.now(datetime.timezone.utc).isoformat()}
    write(launcher, row)
    env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    start = time.monotonic()
    def started(pid):
        row['pid'] = pid
        write(launcher, row)
    code, pid = execute(command, log, max(900, epochs * 15 + 180), env, started)
    row.update(returncode=code, pid=pid, status='completed' if code == 0 else 'interrupted' if code == -9 else 'failed')
    if code == 0:
        verify = [sys.executable, str(ROOT / 'scripts/verify_prototype_validation.py'),
                  '--checkpoint', str(run / 'best.pt'), '--output', str(run / 'reload.json')]
        check, _ = execute(verify, run / 'reload.log', 180, env)
        row['reload_returncode'] = row['reload_code'] = check
        row['result'] = json.loads((run / 'result.json').read_text())
        row['actual_main_steps'] = row['result']['stats']['main_steps']
        row['best_epoch'] = row['result']['metrics']['best_epoch']
        row['peak_cuda_allocated_mib'] = row['result']['peak_cuda_allocated_mib']
        if check:
            row['status'] = 'verification_failed'
        else:
            row['metrics'] = selected_metrics(run)
            assert row['metrics']['samples'] == counts['dev.pkl']
            write(run / 'round3-metrics.json', row['metrics'])
    trace_path = run / 'epoch-trace.json'
    row['actual_epochs'] = len(json.loads(trace_path.read_text())) if trace_path.exists() else 0
    row.update(finished_at=datetime.datetime.now(datetime.timezone.utc).isoformat(), elapsed_seconds=time.monotonic()-start)
    write(launcher, row)
    print(json.dumps(row, indent=2))
    if row['status'] != 'completed':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
