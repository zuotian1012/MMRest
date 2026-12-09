"""Summarize modular ablation runs: validation/test metrics, 3-seed mean±std, and modality separation."""
import argparse
import json
import statistics
from pathlib import Path
import numpy as np
import torch


def compute_metrics(preds, truths):
    preds = np.asarray(preds, dtype=float).reshape(-1)
    truths = np.asarray(truths, dtype=float).reshape(-1)
    mae = float(np.mean(np.abs(preds - truths)))
    corr = float(np.corrcoef(preds, truths)[0, 1]) if len(preds) > 1 else float('nan')
    acc7 = float(np.mean(np.round(np.clip(preds, -3, 3)) == np.round(np.clip(truths, -3, 3))) * 100)
    acc5 = float(np.mean(np.round(np.clip(preds, -2, 2)) == np.round(np.clip(truths, -2, 2))) * 100)
    acc2_all = float(np.mean((preds >= 0) == (truths >= 0)) * 100)
    nz = truths != 0
    acc2_n0 = float(np.mean((preds[nz] > 0) == (truths[nz] > 0)) * 100) if nz.any() else float('nan')
    return dict(mae=mae, corr=corr, acc5=acc5, acc7=acc7, acc2_all=acc2_all, acc2_n0=acc2_n0, f1_n0=float('nan'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run_root', type=Path, required=True)
    parser.add_argument('--split', choices=['valid', 'test'], default='valid')
    parser.add_argument('--save_json', type=Path, default=None)
    args = parser.parse_args()

    plan = json.loads((args.run_root / 'plan-results.json').read_text(encoding='utf-8'))
    print(f'{"Variant":<15} {"Seed":>5} {"MAE":>7} {"Corr":>7} {"Acc5":>6} {"Acc7":>6} {"Acc2_n0":>7} {"F1_n0":>6} {"ModMI":>7} {"ModPred":>7} {"EffK":>5}')
    print('-' * 94)
    grouped = {}
    for row in plan['runs']:
        v = row['variant']
        seed = row['seed']
        if row['status'] != 'passed':
            print(f'{v:<15} {seed:>5}  [{row["status"]}]')
            continue
        rdir = Path(row['config']['run_dir'])
        res = json.loads((rdir / 'result.json').read_text(encoding='utf-8'))

        if args.split == 'test' and 'corr' in res['metrics']:
            rm = res['metrics']
            m = dict(
                mae=float(rm['mae']),
                corr=float(rm['corr']),
                acc5=float(rm['mult_a5']) * 100,
                acc7=float(rm['mult_a7']) * 100,
                acc2_all=float(rm['acc2']) * 100,
                acc2_n0=float(rm['acc_2_non0']) * 100,
                f1_all=float(rm['f1']) * 100,
                f1_n0=float(rm['f_score_non0']) * 100,
            )
        else:
            pred_pt = rdir / ('best.validation-predictions.pt' if args.split == 'valid' else 'best.test-predictions.pt')
            if pred_pt.exists():
                d = torch.load(pred_pt, map_location='cpu', weights_only=False)
                m = compute_metrics(d['predictions'].numpy(), d['truths'].numpy())
            else:
                m = dict(mae=float(res['metrics']['mae']), corr=float('nan'),
                         acc5=float('nan'), acc7=float('nan'), acc2_all=float('nan'),
                         acc2_n0=float('nan'), f1_n0=float('nan'))

        mod_mi = mod_pred = eff_k = float('nan')
        pop_file = rdir / 'best-prototype-population.json'
        if pop_file.exists():
            pop = json.loads(pop_file.read_text(encoding='utf-8'))
            mod_mi = float(pop.get('modality_mutual_information_nats', float('nan')))
            mod_pred = float(pop.get('modality_predictability', float('nan')))
            eff_k = float(pop.get('effective_usage', float('nan')))
        m.update(mod_mi=mod_mi, mod_pred=mod_pred, eff_k=eff_k)
        grouped.setdefault(v, []).append(m)
        print(f'{v:<15} {seed:>5} {m["mae"]:>7.4f} {m["corr"]:>7.4f} {m["acc5"]:>6.2f} {m["acc7"]:>6.2f} {m["acc2_n0"]:>7.2f} {m["f1_n0"]:>6.2f} {mod_mi:>7.4f} {mod_pred:>7.4f} {eff_k:>5.2f}')

    summary_out = {}
    if any(len(rows) > 1 for rows in grouped.values()):
        print('\n=== Multi-seed Mean +/- Std (ddof=1) ===')
        for v, rows in grouped.items():
            if len(rows) < 2:
                continue
            summary_out[v] = {}
            for k in ('mae', 'corr', 'acc5', 'acc7', 'acc2_all', 'acc2_n0', 'f1_all', 'f1_n0', 'mod_mi', 'mod_pred', 'eff_k'):
                vals = [r[k] for r in rows if k in r and not np.isnan(r[k])]
                if vals:
                    summary_out[v][k] = {'mean': statistics.mean(vals), 'std': statistics.stdev(vals) if len(vals) > 1 else 0.0}
            def fmt(k, dec=4):
                if k not in summary_out[v]:
                    return 'nan'
                return f'{summary_out[v][k]["mean"]:.{dec}f} +/- {summary_out[v][k]["std"]:.{dec}f}'
            print(f'{v:<15} (n={len(rows)}): MAE={fmt("mae", 4)} | Corr={fmt("corr", 4)} | Acc5={fmt("acc5", 2)} | Acc7={fmt("acc7", 2)} | Acc2_all={fmt("acc2_all", 2)} | Acc2_n0={fmt("acc2_n0", 2)} | F1_all={fmt("f1_all", 2)} | F1_n0={fmt("f1_n0", 2)}')

    if args.save_json is not None:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_json.write_text(json.dumps({'per_variant': grouped, 'summary': summary_out}, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
