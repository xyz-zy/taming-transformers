"""AE warmup scatter plots — final metrics vs warmup duration (250k runs).

Usage:
  python3 plot_ae_warmup_scatter_250k.py                  # full 2×3
  python3 plot_ae_warmup_scatter_250k.py --nox             # trained only
  python3 plot_ae_warmup_scatter_250k.py --recloss          # 1×3: L1, LPIPS, rFID
  python3 plot_ae_warmup_scatter_250k.py --nox --recloss    # combined
"""
import argparse
import json
import numpy as np
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOTS = [
    Path("/mnt/data3/vqgan_nodisc_imagenet100_20k_ref128_250k_runs"),
]
OUT = Path("/mnt/data/vqgan_nodisc_imagenet100_20k_ref128_250k")


def find_run(pattern):
    cands = []
    for root in ROOTS:
        cands.extend(sorted(root.glob(pattern)))
    return cands[-1] if cands else None


def get_final_metrics(run_dir):
    if not run_dir:
        return None
    p = run_dir / "metrics.jsonl"
    if not p.exists():
        return None
    last_val, last_val_rfid, last_train = None, None, None
    for line in open(p):
        r = json.loads(line)
        if "val" in r:
            last_val = r
            if r["val"].get("val/rfid") is not None:
                last_val_rfid = r
        if "train/codebook_eff_dim_99" in r:
            last_train = r
    if not last_val:
        return None
    v = last_val["val"]
    rec = v.get("val/rec_loss")
    lpips = v.get("val/lpips")
    rfid = last_val_rfid["val"]["val/rfid"] if last_val_rfid else None
    return {
        "rec_loss": rec,
        "l1": (rec - lpips) if rec and lpips else None,
        "lpips": lpips,
        "rfid": rfid,
        "cb_used": v.get("val/codebook_used"),
        "eff_dim": last_train.get("train/codebook_eff_dim_99") if last_train else None,
    }


WARM_STEPS = [1000, 5000, 10000, 15000, 20000, 30000, 40000]
CB_CONFIGS = [
    (1024, "cb1k", "tab:blue", "$|\\mathcal{C}|$ = 1k", 10),
    (16384, "cb16k", "tab:orange", "$|\\mathcal{C}|$ = 16k", 14),
    (65536, "cb65k", "tab:green", "$|\\mathcal{C}|$ = 65k", 16),
]

ALL_METRICS = [
    ("l1", "L1 \u2193"),
    ("lpips", "LPIPS \u2193"),
    ("rec_loss", "Rec Loss \u2193"),
    ("eff_dim", "CB Dim \u2191"),
    ("cb_util", "CB Util %"),
    ("rfid", "rFID \u2193"),
]
RECLOSS_METRICS = [
    ("l1", "L1 \u2193"),
    ("lpips", "LPIPS \u2193"),
    ("rfid", "rFID \u2193"),
]


def load_trained():
    trained = {}
    for ae_steps in WARM_STEPS:
        for n_embed, cb_tag, _, _, _ in CB_CONFIGS:
            d = find_run(f"2*_ae_constlr_warm{ae_steps//1000}k_v4_ref128_{cb_tag}_const2.88e-4_to250k")
            m = get_final_metrics(d) if d else None
            if m:
                m["cb_util"] = m["cb_used"] / n_embed * 100 if m.get("cb_used") else None
                trained[(ae_steps, n_embed)] = m
    for n_embed, cb_tag, _, _, _ in CB_CONFIGS:
        d = find_run(f"2*_ref128_v4_{cb_tag}_fresh_const2.88e-4_250k")
        m = get_final_metrics(d) if d else None
        if m:
            m["cb_util"] = m["cb_used"] / n_embed * 100 if m.get("cb_used") else None
            trained[(0, n_embed)] = m
    return trained


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nox", action="store_true")
    parser.add_argument("--recloss", action="store_true")
    args = parser.parse_args()

    trained = load_trained()

    metrics = RECLOSS_METRICS if args.recloss else ALL_METRICS
    nrows = 1 if args.recloss else 2
    ncols = 3
    all_trained_steps = [0] + WARM_STEPS

    fig, axes_raw = plt.subplots(nrows, ncols, figsize=(16, 4.5 * nrows))
    if nrows == 1:
        axes = [axes_raw]
    else:
        axes = axes_raw

    for idx, (metric_key, ylabel) in enumerate(metrics):
        ax = axes[idx // ncols][idx % ncols] if nrows > 1 else axes[0][idx]
        for n_embed, cb_tag, color, label, R in CB_CONFIGS:
            tx, ty = [], []
            for s in all_trained_steps:
                m = trained.get((s, n_embed))
                if m and m.get(metric_key) is not None:
                    tx.append(s)
                    ty.append(m[metric_key])
            if tx:
                ax.plot(tx, ty, "o-", color=color, ms=6, lw=1.5, label=label)

        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_xlabel("AE Warm-up Steps", fontsize=10)
        ax.set_xticks(all_trained_steps)
        ax.set_xticklabels(["0", "1k", "5k", "10k", "15k", "20k", "30k", "40k"], fontsize=8)
        ax.set_xlim(-1000, 42000)
        ax.grid(True, alpha=0.3)
        lfs = 9 if args.recloss else 8
        if idx == 0:
            ax.legend(fontsize=lfs, loc="best", ncol=1 if args.recloss else 2)

    fig.suptitle("VQGAN on ImageNet-100 (20k): Final Metrics at 250k Steps", fontsize=13,
                 y=1.0 if args.recloss else 0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.96] if not args.recloss else None)

    parts = ["ae_warmup_scatter_250k"]
    if args.nox:
        parts.append("nox")
    if args.recloss:
        parts.append("recloss")
    out = OUT / f"{'_'.join(parts)}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
