"""Phase 2 tables (docs/phase2_tables.md), error breakdowns and the degradation figure, from result files."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES, PRED = ROOT / "results/phase2", ROOT / "data/predictions/phase2"
BLUE, INK, MUTED, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"
NAMES = {
    "ext__afdb__ltafdb__w60": "E6 AFDB → LTAFDB", "ext__ltafdb__afdb__w60": "E6 LTAFDB → AFDB",
    "ext__afdb__mitdb__w60": "E7 AFDB → MITDB", "ext__afdb+ltafdb__mitdb__w60": "E7 AFDB+LTAFDB → MITDB",
    "ext__afdb__nsrdb__w60": "E7 AFDB → NSRDB", "ext__afdb+ltafdb__nsrdb__w60": "E7 AFDB+LTAFDB → NSRDB",
    "ext__afdb__cinc2017__w30": "E8 AFDB → CinC 2017 (30 s)", "ext__afdb+ltafdb__cinc2017__w30": "E8 AFDB+LTAFDB → CinC 2017 (30 s)",
    "dev_w30_labelled": "E9 30 s, çapraz doğrulama", "dev_w60_labelled": "E9 60 s, çapraz doğrulama",
    "dev_w120_labelled": "E9 120 s, çapraz doğrulama", "dl__dev_w60_labelled": "E10 60 s, aynı katlar (1. tekrar)",
}
SCORE = "xgb|time+nonlinear|0"


def ci(r, k, scale=100, digits=1):
    if pd.isna(r[k]) or (k in ("sensitivity", "ppv") and r.af_windows == 0):  # undefined without AF
        return "–"
    return f"{scale * r[k]:.{digits}f} [{scale * r[k + '_lo']:.{digits}f}, {scale * r[k + '_hi']:.{digits}f}]"


def table(m, tags, head):
    out = [f"| {head} | Model | Pencere (AF) | ROC-AUC | Duyarlılık % | Özgüllük % | PPV % | MCC | Yanlış alarm/saat |",
           "|---|---|---|---|---|---|---|---|---|"]
    for t in tags:
        for _, r in m[m.tag == t].iterrows():
            auc = "–" if pd.isna(r.roc_auc) else f"{r.roc_auc:.4f} [{r.roc_auc_lo:.4f}, {r.roc_auc_hi:.4f}]"
            mcc = "–" if pd.isna(r.mcc) else f"{r.mcc:.3f}"
            out.append(f"| {NAMES[t]} | {r.model.upper()} | {r.windows} ({r.af_windows}) | {auc} | {ci(r, 'sensitivity')} | "
                       f"{ci(r, 'specificity')} | {ci(r, 'ppv')} | {mcc} | {r.false_alarms_per_hour:.2f} |")
    return out


def breakdowns():
    rows = []
    for t in [t for t in NAMES if t.startswith("ext__")]:
        d = pd.read_parquet(PRED / f"{t}.parquet")
        neg = d[d.y == 0].assign(false_alarm=lambda x: x[SCORE] >= 0.5)
        for rh, g in neg.groupby("main_rhythm"):
            rows.append({"tag": t, "rhythm": rh, "windows": len(g), "false_alarm_rate": g.false_alarm.mean()})
    out = pd.DataFrame(rows)
    out.to_csv(RES / "e6_e8_false_alarms_by_rhythm.csv", index=False)
    d = pd.read_parquet(PRED / "ext__afdb+ltafdb__cinc2017__w30.parquet")
    from rraf.metrics import summary
    q = []
    for name, keep in (("all", d.y >= 0), ("detectors agree >= 0.9", d.qrs_agreement >= 0.9),
                       ("detectors agree < 0.9", d.qrs_agreement < 0.9), ("N and AF records only", d.main_rhythm.isin(["N", "AFIB"]))):
        q.append({"subset": name, "windows": int(keep.sum()), **summary(d.y[keep].to_numpy(), d[SCORE][keep].to_numpy(float))})
    pd.DataFrame(q).to_csv(RES / "e8_cinc_subsets.csv", index=False)
    return out, pd.DataFrame(q)


def figure(m):
    tags = [t for t in NAMES if t.startswith("ext__")]
    x = m[(m.model == "xgb") & (m.features == "time+nonlinear") & m.tag.isin(tags)].set_index("tag").loc[tags[::-1]]
    fig, axes = plt.subplots(1, 3, figsize=(10, 4.2), sharey=True, layout="constrained")
    for ax, k, title in zip(axes, ("sensitivity", "specificity", "ppv"), ("Duyarlılık %", "Özgüllük %", "PPV %")):
        y = np.arange(len(x))
        v, lo, hi = 100 * x[k], 100 * x[k + "_lo"], 100 * x[k + "_hi"]
        ok = (v.notna() & ((x.af_windows > 0) | (k == "specificity"))).to_numpy()
        ax.errorbar(v[ok], y[ok], xerr=[(v - lo)[ok], (hi - v)[ok]], fmt="o", ms=6, color=BLUE, ecolor=BLUE, elinewidth=1.5, capsize=0)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.set_xlim(0, 102)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.tick_params(colors=MUTED)
        for yi, has in zip(y, ok):
            if not has:
                ax.text(2, yi, "AF yok", va="center", color=MUTED, fontsize=9)
    axes[0].set_yticks(np.arange(len(x)), [NAMES[t] for t in x.index], color=INK)
    fig.savefig(ROOT / "figures/e6_e8_degradation.png", dpi=200, facecolor="white")


def main():
    m = pd.read_csv(RES / "e3_e4_metrics.csv")
    d = pd.read_csv(RES / "e3_auc_differences.csv")
    full = m[m.features == "time+nonlinear"]
    out = ["# Faz 2 tabloları", "", "`scripts/make_phase2_report.py` ile sonuç dosyalarından üretildi. Ana veri tanımı (K1). "
           "Öznitelikler: zaman + doğrusal olmayan; eşik 0,5. GA: denek düzeyinde kümelenmiş bootstrap (2000). "
           "Dış testlerde model, test veritabanını hiç görmeden tüm geliştirme verisinde eğitildi.", "",
           "## T4. Dış testler (E6–E8)", ""]
    out += table(full, [t for t in NAMES if t.startswith("ext__")], "Eğitim → test")
    out += ["", "## T5. Pencere uzunluğu (E9), 5×5 kayıt-gruplu çapraz doğrulama", ""]
    out += table(full[full.model.isin(["lr", "xgb"])], ["dev_w30_labelled", "dev_w60_labelled", "dev_w120_labelled"], "Pencere")
    out += ["", "Pencere sayısı uzunluğa göre değiştiği için satırlar aynı birimi ölçmez; yanlış alarm/saat karşılaştırılabilir.", ""]
    dl = m[m.tag == "dl__dev_w60_labelled"]
    out += ["## T6. Derin öğrenme referansı (E10), aynı 5 kat", ""]
    out += table(dl.assign(model=dl.model.str.replace("cnn_bilstm", "CNN+BiLSTM")), ["dl__dev_w60_labelled"], "Kurulum")
    b = boot_diff()
    if b is not None:
        out += ["", f"AUC farkı (CNN+BiLSTM − XGBoost): {b[0]:+.4f} [{b[1]:+.4f}, {b[2]:+.4f}], eşleştirilmiş kayıt bootstrap'i."]
    rh, cs = breakdowns()
    out += ["", "## T7. Yanlış alarm oranı, ritme göre (XGBoost)", "", "| Test | Ritim | Pencere | Yanlış alarm % |", "|---|---|---|---|"]
    for _, r in rh[rh.windows >= 10].iterrows():
        out.append(f"| {NAMES[r.tag]} | {r.rhythm} | {r.windows} | {100 * r.false_alarm_rate:.1f} |")
    out += ["", "## T8. CinC 2017 alt kümeleri (AFDB+LTAFDB modeli)", "", "| Alt küme | Pencere | ROC-AUC | Duyarlılık % | Özgüllük % | PPV % |", "|---|---|---|---|---|---|"]
    for _, r in cs.iterrows():
        out.append(f"| {r.subset} | {r.windows} | {r.roc_auc:.4f} | {100 * r.sensitivity:.1f} | {100 * r.specificity:.1f} | {100 * r.ppv:.1f} |")
    (ROOT / "docs/phase2_tables.md").write_text("\n".join(out) + "\n")
    figure(m)


def boot_diff():
    p = PRED / "dl__dev_w60_labelled.parquet"
    if not p.exists():
        return None
    from rraf.metrics import ClusterAUC, cluster_weights, percentile_ci
    d = pd.read_parquet(p)
    a = ClusterAUC(d.y, d["cnn_bilstm|rr_sequence|0"].astype(float), d.subject)
    b = ClusterAUC(d.y, d[SCORE].astype(float), d.subject)
    w = cluster_weights(len(a.names), 2000, 0)
    diff = a(w) - b(w)
    pd.DataFrame({"delta_auc": [a() - b()], "lo": [percentile_ci(diff)[0]], "hi": [percentile_ci(diff)[1]]}).to_csv(RES / "e10_auc_difference.csv", index=False)
    return a() - b(), *percentile_ci(diff)


if __name__ == "__main__":
    main()
