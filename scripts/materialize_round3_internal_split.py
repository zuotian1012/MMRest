"""Recreate the preregistered video-disjoint split using only MOSI train.pkl.

Refuses to overwrite any output. The source must match the recorded training
file hash. Never searches for or opens the sealed test split.
"""
import argparse
import hashlib
import json
import pickle
from pathlib import Path


def build(source, plan):
    raw = source.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == plan['source_train_sha256']
    data = pickle.loads(raw)
    train_ids, valid_ids = plan['train_indices'], plan['valid_indices']
    assert sorted(train_ids + valid_ids) == list(range(len(data)))
    assert not set(train_ids) & set(valid_ids)
    grouped = lambda indices: {data[i][2].rsplit('_', 1)[0] for i in indices}
    assert not grouped(train_ids) & grouped(valid_ids)
    assert grouped(valid_ids) == set(plan['held_out_video_ids'])
    assert len(train_ids) == plan['train_count'] and len(valid_ids) == plan['valid_count']
    return {name: pickle.dumps([data[i] for i in indices], protocol=4)
            for name, indices in [('train.pkl', train_ids), ('dev.pkl', valid_ids)]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-train', type=Path, required=True)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output-mosi', type=Path, required=True)
    parser.add_argument('--verify-existing', action='store_true')
    args = parser.parse_args()
    assert args.source_train.name == 'train.pkl'
    plan = json.loads(args.plan.read_text())
    files = build(args.source_train, plan)
    assert args.output_mosi.resolve() != args.source_train.parent.resolve()
    if args.verify_existing:
        for name, raw in files.items():
            assert (args.output_mosi / name).read_bytes() == raw, name
    else:
        assert not args.output_mosi.exists(), 'Output must be a new directory'
        args.output_mosi.mkdir(parents=True)
        for name, raw in files.items():
            (args.output_mosi / name).write_bytes(raw)
    print(json.dumps({'verified_existing': args.verify_existing,
                      'files': {k: hashlib.sha256(v).hexdigest() for k, v in files.items()},
                      'group_disjoint': True, 'source': str(args.source_train)}, indent=2))


if __name__ == '__main__':
    main()
