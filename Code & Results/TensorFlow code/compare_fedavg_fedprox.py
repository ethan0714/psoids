#!/usr/bin/env python3
"""Compare PSO+FedAvg vs PSO+FedProx (μ=0.1) results under Non-IID (num_classes=3)."""

import numpy as np
import os

BASE = os.path.join(os.path.dirname(__file__),
                    '..', 'OUTPUTS', 'output_tensorflow',
                    'results_cicids_pso', 'num_classes_3_fnn')

CONFIGS = [
    'K50_0.1', 'K50_0.25', 'K50_0.5', 'K50_0.75', 'K50_1',
    'K100_0.1', 'K100_0.25', 'K100_0.5', 'K100_0.75', 'K100_1',
]

def load_best(filepath, mode='max'):
    """Load a metric file and return (best_value, best_round_1indexed)."""
    if not os.path.exists(filepath):
        return (float('nan'), -1)
    data = np.loadtxt(filepath)
    if mode == 'max':
        idx = int(np.argmax(data))
    else:
        idx = int(np.argmin(data))
    return (float(data[idx]), idx + 1)


def convergence_round(filepath, threshold):
    """Return the first round (1-indexed) where metric >= threshold, or -1."""
    if not os.path.exists(filepath):
        return -1
    data = np.loadtxt(filepath)
    idxs = np.where(data >= threshold)[0]
    return int(idxs[0]) + 1 if len(idxs) > 0 else -1


# ---- Collect results ----
rows_avg = []
rows_prox = []

for cfg in CONFIGS:
    for prefix, rows in [('PSO_', rows_avg),
                          ('PSO_FedProx_mu0.1_', rows_prox)]:
        ea, ea_r = load_best(os.path.join(BASE, f'{prefix}eval_accuracy_{cfg}.txt'), 'max')
        ta, ta_r = load_best(os.path.join(BASE, f'{prefix}test_accuracy_{cfg}.txt'), 'max')
        el, el_r = load_best(os.path.join(BASE, f'{prefix}eval_loss_{cfg}.txt'), 'min')
        tl, tl_r = load_best(os.path.join(BASE, f'{prefix}train_loss_{cfg}.txt'), 'min')
        rows.append({
            'cfg': cfg, 'ea': ea, 'ea_r': ea_r,
            'ta': ta, 'ta_r': ta_r,
            'el': el, 'el_r': el_r,
            'tl': tl, 'tl_r': tl_r,
        })

# ---- Print FedAvg table ----
print('=' * 130)
print('PSO + FedAvg (AVERAGING_MODEL=0) — Non-IID (num_classes=3)')
print('=' * 130)
hdr = f'{"Config":<12} {"BestEvalAcc":<14} {"@Rnd":<6} {"BestTestAcc":<14} {"@Rnd":<6} {"BestEvalLoss":<14} {"@Rnd":<6} {"BestTrainLoss":<14} {"@Rnd":<6}'
print(hdr)
print('-' * 130)
for r in rows_avg:
    print(f'{r["cfg"]:<12} {r["ea"]:<14.6f} {r["ea_r"]:<6} '
          f'{r["ta"]:<14.6f} {r["ta_r"]:<6} '
          f'{r["el"]:<14.6f} {r["el_r"]:<6} '
          f'{r["tl"]:<14.6f} {r["tl_r"]:<6}')

# ---- Print FedProx table ----
print()
print('=' * 130)
print('PSO + FedProx (μ=0.1) — Non-IID (num_classes=3)')
print('=' * 130)
print(hdr)
print('-' * 130)
for r in rows_prox:
    print(f'{r["cfg"]:<12} {r["ea"]:<14.6f} {r["ea_r"]:<6} '
          f'{r["ta"]:<14.6f} {r["ta_r"]:<6} '
          f'{r["el"]:<14.6f} {r["el_r"]:<6} '
          f'{r["tl"]:<14.6f} {r["tl_r"]:<6}')

# ---- Accuracy Diff (FedProx − FedAvg) ----
print()
print('=' * 130)
print('Accuracy Difference: FedProx − FedAvg (positive = FedProx better)')
print('=' * 130)
print(f'{"Config":<12} {"ΔEvalAcc":<14} {"ΔTestAcc":<14} {"ΔEvalLoss":<14} {"ΔTrainLoss":<14}')
print('-' * 130)
for ra, rp in zip(rows_avg, rows_prox):
    d_ea = rp['ea'] - ra['ea']
    d_ta = rp['ta'] - ra['ta']
    d_el = rp['el'] - ra['el']  # lower is better, so negative = FedProx better
    d_tl = rp['tl'] - ra['tl']
    print(f'{ra["cfg"]:<12} {d_ea:+<14.6f} {d_ta:+<14.6f} {d_el:+<14.6f} {d_tl:+<14.6f}')

# ---- Convergence speed ----
print()
print('=' * 130)
print('Convergence Speed: First round to reach 93% eval accuracy')
print('=' * 130)
print(f'{"Config":<12} {"FedAvg@93%":<14} {"FedProx@93%":<14} {"Diff(rounds)":<14} {"Note":<30}')
print('-' * 130)
for cfg in CONFIGS:
    f_avg = os.path.join(BASE, f'PSO_eval_accuracy_{cfg}.txt')
    f_prox = os.path.join(BASE, f'PSO_FedProx_mu0.1_eval_accuracy_{cfg}.txt')
    c_avg = convergence_round(f_avg, 0.93)
    c_prox = convergence_round(f_prox, 0.93)
    s_avg = str(c_avg) if c_avg > 0 else 'N/A'
    s_prox = str(c_prox) if c_prox > 0 else 'N/A'
    if c_avg > 0 and c_prox > 0:
        diff = c_avg - c_prox
        note = f'FedProx faster by {diff} rounds' if diff > 0 else (
               f'FedAvg faster by {-diff} rounds' if diff < 0 else 'Same')
    else:
        diff_s = 'N/A'
        note = ''
        diff = 'N/A'
    print(f'{cfg:<12} {s_avg:<14} {s_prox:<14} {str(diff):<14} {note:<30}')

print('\nDone.')
