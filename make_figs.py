import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

def _find_metric_files(root: Path) -> List[Path]:
    return sorted(root.rglob('metrics.npz'))

def _safe_load_npz(p: Path) -> Dict:
    d = dict(np.load(p, allow_pickle=True))
    for k, v in list(d.items()):
        if isinstance(v, np.ndarray) and v.shape == ():
            d[k] = v.item()
    return d

def _maybe_load_config(p: Path) -> Dict:
    cfg = {}
    j = p.with_name('config.json')
    y = p.with_name('config.yaml')
    if j.exists():
        try: cfg = json.loads(j.read_text())
        except Exception: pass
    elif y.exists():
        try:
            for line in y.read_text().splitlines():
                if ':' in line and not line.strip().startswith('#'):
                    k, v = line.split(':', 1)
                    cfg[k.strip()] = v.strip()
        except Exception:
            pass
    return cfg

def _extract_label_from_path(p: Path) -> str:
    label = p.parent.name or p.parent.parent.name
    return label

def _set_default_style():
    matplotlib.rcParams['figure.figsize'] = (6.0, 4.0)
    matplotlib.rcParams['savefig.bbox'] = 'tight'
    matplotlib.rcParams['axes.grid'] = True
    matplotlib.rcParams['font.size'] = 11
    matplotlib.rcParams['legend.frameon'] = False
    matplotlib.rcParams['figure.dpi'] = 200

def _mean_last(arr, k: int = 1):
    if arr is None: return None
    arr = np.asarray(arr).reshape(-1)
    k = max(1, min(k, arr.shape[0]))
    return float(np.mean(arr[-k:]))

def _get_scalar(metrics: Dict, keys: List[str], default=None):
    for k in keys:
        if k in metrics and np.size(metrics[k]) > 0:
            v = metrics[k]
            if isinstance(v, np.ndarray) and v.ndim > 0:
                return _mean_last(v, k=1)
            try: return float(v)
            except Exception: pass
    return default

def _get_timeseries(metrics: Dict, key: str):
    v = metrics.get(key, None)
    if v is None: return None
    return np.asarray(v).reshape(-1)

def _compute_calibration_points(metrics: Dict):
    if 'mse_points' in metrics and 'pred_var_points' in metrics:
        return np.asarray(metrics['mse_points']).reshape(-1), np.asarray(metrics['pred_var_points']).reshape(-1)
    for yk in ['y','y_true','targets']:
        if yk in metrics: y = np.asarray(metrics[yk]).reshape(-1); break
    else:
        raise KeyError('Need mse_points/pred_var_points or y/mu/sigma2 for calibration')
    mu = None
    for mk in ['mu','pred_mean','y_hat','y_pred']:
        if mk in metrics: mu = np.asarray(metrics[mk]).reshape(-1); break
    if mu is None: raise KeyError('Missing predicted mean')
    s2 = None
    for vk in ['sigma2','var','pred_var']:
        if vk in metrics: s2 = np.asarray(metrics[vk]).reshape(-1); break
    if s2 is None:
        if 'var_aleatoric' in metrics and 'var_epistemic' in metrics:
            s2 = np.asarray(metrics['var_aleatoric']).reshape(-1) + np.asarray(metrics['var_epistemic']).reshape(-1)
    if s2 is None: raise KeyError('Missing predictive variance')
    mse = (y - mu)**2
    return mse, s2

def _fit_line(x, y):
    x = np.asarray(x).reshape(-1)
    y = np.asarray(y).reshape(-1)
    if x.size == 0 or y.size == 0: return float('nan'), float('nan'), float('nan')
    X = np.vstack([x, np.ones_like(x)]).T
    a, b = np.linalg.lstsq(X, y, rcond=None)[0]
    y_hat = a*x + b
    ss_res = float(np.sum((y - y_hat)**2))
    ss_tot = float(np.sum((y - np.mean(y))**2)) if y.size > 0 else 0.0
    r2 = 1.0 - (ss_res / ss_tot if ss_tot > 0 else 0.0)
    return float(a), float(b), float(r2)

def fig_structured_vs_unstructured(root: Path, outdir: Path):
    _set_default_style()
    files = _find_metric_files(root)
    if not files: raise FileNotFoundError(f'No metrics.npz under {root}')
    groups = {'unstructured': [], 'structured': []}
    for f in files:
        m = _safe_load_npz(f)
        cfg = _maybe_load_config(f)
        label = _extract_label_from_path(f)
        structured = None
        for k in ['structured','is_structured','structured_kl']:
            if k in m: structured = bool(m[k]); break
            if k in cfg:
                val = cfg[k]
                if isinstance(val, str): val = val.strip().lower() in ('1','true','yes','y')
                structured = bool(val); break
        if structured is None: structured = ('struct' in label.lower())
        item = {'file': str(f), 'label': label, 'nll_ts': _get_timeseries(m,'nll'), 'kl_ts': _get_timeseries(m,'kl'),
                'nll': _get_scalar(m,['final_nll','nll']), 'kl': _get_scalar(m,['final_kl','kl'])}
        groups['structured' if structured else 'unstructured'].append(item)
    has_ts = any(g['nll_ts'] is not None for g in groups['structured'] + groups['unstructured'])
    outdir.mkdir(parents=True, exist_ok=True)
    pdf = outdir / 'F1_structured_vs_unstructured.pdf'
    png = outdir / 'F1_structured_vs_unstructured.png'
    import numpy as np
    if has_ts:
        plt.figure()
        for mode, items in groups.items():
            for it in items:
                y = it['nll_ts']
                if y is None: continue
                x = np.arange(1, y.shape[0]+1)
                plt.plot(x, y, label=f"{mode}: {it['label']}")
        plt.xlabel('Training step / epoch')
        plt.ylabel('NLL')
        plt.title('Structured vs Unstructured - NLL over training')
        plt.legend()
        plt.savefig(pdf); plt.savefig(png); plt.close()
    else:
        names, nlls, kls, modes = [], [], [], []
        for mode, items in groups.items():
            for it in items:
                if it['nll'] is None and it['kl'] is None: continue
                names.append(it['label']); modes.append(mode)
                nlls.append(it['nll'] if it['nll'] is not None else float('nan'))
                kls.append(it['kl'] if it['kl'] is not None else float('nan'))
        idx = np.arange(len(names))
        width = 0.4
        plt.figure()
        plt.bar(idx - width/2, nlls, width, label='NLL')
        plt.bar(idx + width/2, kls, width, label='KL')
        plt.xticks(idx, [f"{m}\n{n}" for m, n in zip(modes, names)], rotation=45, ha='right')
        plt.ylabel('Value')
        plt.title('Structured vs Unstructured - final NLL & KL')
        plt.legend()
        plt.tight_layout()
        plt.savefig(pdf); plt.savefig(png); plt.close()
    print(f'[F1] wrote {pdf} and {png}')

def fig_algorithms_latency_pareto(root: Path, outdir: Path):
    _set_default_style()
    files = _find_metric_files(root)
    if not files: raise FileNotFoundError(f'No metrics.npz under {root}')
    xs, ys, labels = [], [], []
    for f in files:
        m = _safe_load_npz(f)
        cfg = _maybe_load_config(f)
        algo = cfg.get('algo','') or _extract_label_from_path(f)
        nll = _get_scalar(m, ['final_nll','nll'])
        latency = _get_scalar(m, ['latency_ms','inference_ms','update_ms'])
        if nll is None or latency is None: continue
        xs.append(latency); ys.append(nll); labels.append(algo)
    if not xs: raise RuntimeError('Need latency_ms and nll in metrics')
    xs = np.asarray(xs); ys = np.asarray(ys)
    is_pareto = np.ones(xs.shape[0], dtype=bool)
    for i in range(xs.shape[0]):
        if is_pareto[i]:
            is_pareto[is_pareto] = (xs[is_pareto] < xs[i]) | (ys[is_pareto] < ys[i]) | (np.arange(xs.shape[0])[is_pareto] == i)
    outdir.mkdir(parents=True, exist_ok=True)
    pdf = outdir / 'F2_latency_nll_pareto.pdf'
    png = outdir / 'F2_latency_nll_pareto.png'
    plt.figure()
    plt.scatter(xs, ys, marker='o')
    for x, y, lab in zip(xs, ys, labels):
        plt.annotate(lab, (x, y), textcoords='offset points', xytext=(4,4))
    px = xs[is_pareto]; py = ys[is_pareto]; order = np.argsort(px)
    plt.plot(px[order], py[order], linewidth=1.0)
    plt.xlabel('Latency (ms per step)')
    plt.ylabel('NLL')
    plt.title('Algorithms: Latency-NLL Pareto frontier (lower-left better)')
    plt.savefig(pdf); plt.savefig(png); plt.close()
    print(f'[F2] wrote {pdf} and {png}')

def fig_baselines_vs_latenttrack(root: Path, outdir: Path, which: str = 'NLL'):
    _set_default_style()
    files = _find_metric_files(root)
    if not files: raise FileNotFoundError(f'No metrics.npz under {root}')
    rows = []
    for f in files:
        m = _safe_load_npz(f); cfg = _maybe_load_config(f)
        label = cfg.get('method','') or cfg.get('model','') or _extract_label_from_path(f)
        row = {'label': label, 'rmse_id': _get_scalar(m,['rmse_id','final_rmse_id']), 'rmse_ood': _get_scalar(m,['rmse_ood','final_rmse_ood']),
               'nll_id': _get_scalar(m,['nll_id','final_nll_id']), 'nll_ood': _get_scalar(m,['nll_ood','final_nll_ood'])}
        if any(v is not None for k,v in row.items() if k!='label'): rows.append(row)
    if not rows: raise RuntimeError('Need ID/OOD metrics saved (rmse_id/nll_id etc.)')
    labels = [r['label'] for r in rows]
    if which.upper() == 'NLL':
        id_vals = [r['nll_id'] for r in rows]; ood_vals = [r['nll_ood'] for r in rows]; ylabel = 'NLL'; fname = 'F3_baselines_NLL'
    else:
        id_vals = [r['rmse_id'] for r in rows]; ood_vals = [r['rmse_ood'] for r in rows]; ylabel = 'RMSE'; fname = 'F3_baselines_RMSE'
    idx = np.arange(len(labels)); width = 0.4
    outdir.mkdir(parents=True, exist_ok=True)
    pdf = outdir / f'{fname}.pdf'; png = outdir / f'{fname}.png'
    plt.figure()
    plt.bar(idx - width/2, id_vals, width, label='ID')
    plt.bar(idx + width/2, ood_vals, width, label='OOD')
    plt.xticks(idx, labels, rotation=30, ha='right')
    plt.ylabel(ylabel)
    plt.title('Baselines vs LatentTrack')
    plt.legend()
    plt.tight_layout()
    plt.savefig(pdf); plt.savefig(png); plt.close()
    print(f'[F3] wrote {pdf} and {png}')

def fig_ablations(root: Path, outdir: Path):
    _set_default_style()
    files = _find_metric_files(root)
    if not files: raise FileNotFoundError(f'No metrics.npz under {root}')
    series_K = []  # (K, nll, label)
    series_d = []  # (d, nll, label)
    for f in files:
        m = _safe_load_npz(f); cfg = _maybe_load_config(f)
        nll = _get_scalar(m, ['final_nll','nll'])
        if nll is None: continue
        label = _extract_label_from_path(f)
        K = None
        for k in ['K','k','mixture_K']:
            if k in m:
                try: K = int(np.array(m[k]).item()); break
            except Exception: pass
            if k in cfg:
                try: K = int(cfg[k]); break
                except Exception: pass
        d = None
        for dk in ['d','latent_dim','z_dim']:
            if dk in m:
                try: d = int(np.array(m[dk]).item()); break
            except Exception: pass
            if dk in cfg:
                try: d = int(cfg[dk]); break
                except Exception: pass
        if K is not None: series_K.append((K, nll, label))
        if d is not None: series_d.append((d, nll, label))
    outdir.mkdir(parents=True, exist_ok=True)
    if series_K:
        series_K.sort(key=lambda t: t[0])
        xs = [t[0] for t in series_K]; ys = [t[1] for t in series_K]; labs = [t[2] for t in series_K]
        pdf = outdir / 'F4a_nll_vs_K.pdf'; png = outdir / 'F4a_nll_vs_K.png'
        plt.figure(); plt.plot(xs, ys, marker='o')
        for x, y, lab in zip(xs, ys, labs): plt.annotate(lab, (x, y), textcoords='offset points', xytext=(4,4))
        plt.xlabel('Mixture samples K'); plt.ylabel('NLL'); plt.title('Ablation: NLL vs K')
        plt.savefig(pdf); plt.savefig(png); plt.close()
        print(f'[F4a] wrote {pdf} and {png}')
    else:
        print('[F4a] No series for NLL vs K found.')
    if series_d:
        series_d.sort(key=lambda t: t[0])
        xs = [t[0] for t in series_d]; ys = [t[1] for t in series_d]; labs = [t[2] for t in series_d]
        pdf = outdir / 'F4b_nll_vs_d.pdf'; png = outdir / 'F4b_nll_vs_d.png'
        plt.figure(); plt.plot(xs, ys, marker='o')
        for x, y, lab in zip(xs, ys, labs): plt.annotate(lab, (x, y), textcoords='offset points', xytext=(4,4))
        plt.xlabel('Latent dimension d'); plt.ylabel('NLL'); plt.title('Ablation: NLL vs d')
        plt.savefig(pdf); plt.savefig(png); plt.close()
        print(f'[F4b] wrote {pdf} and {png}')
    else:
        print('[F4b] No series for NLL vs d found.')

def fig_calibration_scatter(root: Path, outdir: Path, max_points: int = 5000):
    _set_default_style()
    files = _find_metric_files(root)
    if not files: raise FileNotFoundError(f'No metrics.npz under {root}')
    outdir.mkdir(parents=True, exist_ok=True)
    pdf = outdir / 'F3b_calibration_scatter.pdf'; png = outdir / 'F3b_calibration_scatter.png'
    plt.figure(); legend_entries = []; plotted_any = False
    for f in files:
        try:
            m = _safe_load_npz(f); label = _extract_label_from_path(f)
            mse, v = _compute_calibration_points(m)
            if mse.size > max_points:
                idx = np.random.RandomState(0).choice(mse.size, max_points, replace=False)
                mse = mse[idx]; v = v[idx]
            plt.scatter(v, mse, s=8, alpha=0.5)
            a, b, r2 = _fit_line(v, mse)
            xs = np.linspace(np.min(v), np.max(v), 100)
            ys = a*xs + b
            plt.plot(xs, ys, linewidth=1.0)
            legend_entries.append(f'{label}: slope={a:.2f}, R^2={r2:.2f}')
            plotted_any = True
        except Exception:
            continue
    if not plotted_any:
        raise RuntimeError('No runs contained calibration arrays. Save mse_points/pred_var_points or y/mu/sigma2')
    plt.xlabel('Predicted variance'); plt.ylabel('Squared error'); plt.title('Calibration: MSE vs predicted variance')
    if legend_entries: plt.legend(legend_entries, fontsize=9)
    plt.savefig(pdf); plt.savefig(png); plt.close()
    print(f'[CAL] wrote {pdf} and {png}')

def main():
    parser = argparse.ArgumentParser(description='LatentTrack Figure Generator')
    parser.add_argument('figure', type=str, help='Which figure to make: F1, F2, F3, F4, CAL')
    parser.add_argument('--root', type=str, default='results', help='Root directory with experiment outputs')
    parser.add_argument('--out', type=str, default='figs/ICML', help='Output directory for figures')
    parser.add_argument('--metric', type=str, default='NLL', help='For F3: NLL or RMSE')
    args = parser.parse_args()
    root = Path(args.root); outdir = Path(args.out)
    f = args.figure.strip().upper()
    if f == 'F1': fig_structured_vs_unstructured(root, outdir)
    elif f == 'F2': fig_algorithms_latency_pareto(root, outdir)
    elif f == 'F3': fig_baselines_vs_latenttrack(root, outdir, which=args.metric)
    elif f == 'F4': fig_ablations(root, outdir)
    elif f == 'CAL': fig_calibration_scatter(root, outdir)
    else: raise SystemExit('Unknown figure. Choose from: F1, F2, F3, F4, CAL')

if __name__ == '__main__':
    main()