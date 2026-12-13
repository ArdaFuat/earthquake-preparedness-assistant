"""Live window for watching the fine-tuning run.

Reads results/live_progress.json (written by notebooks/finetune_qlora.ipynb) every 2 seconds and shows:
current phase, progress bars with time left, training/validation loss curve, GPU usage, and the
base vs fine-tuned metrics when they are ready.

Usage:
    python scripts/live_monitor.py            # full run
    python scripts/live_monitor.py --smoke    # smoke run (results/smoke)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("TkAgg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

PHASES = [  # key, label, share of the whole run (for the overall bar)
    ("base_eval", "1/3  Base model test ediliyor", 0.25),
    ("training", "2/3  QLoRA eğitimi", 0.50),
    ("finetuned_eval", "3/3  Eğitilmiş model test ediliyor", 0.25),
]
LABELS = {"setup": "Hazırlık: model yükleniyor", "done": "BİTTİ", **{k: l for k, l, _ in PHASES}}
METRIC_NAMES = {
    "valid_json": "Geçerli JSON", "schema_ok": "Şema uyumu", "missing_f1": "Eksik malzeme F1",
    "expired_f1": "Süresi geçen F1", "citation_correct": "Doğru sayfa atfı", "pct_abs_err": "Yüzde hatası",
    "latency_s": "Süre / örnek (sn)",
}


def gpu_stats() -> str:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).stdout.strip().split(", ")
        util, used, total, temp = out
        return f"GPU %{util}  |  bellek {int(used)/1024:.1f}/{int(total)/1024:.1f} GB  |  {float(temp):.0f}°C"
    except Exception:
        return "GPU bilgisi alınamadı"


def fmt_time(sec: float) -> str:
    sec = max(0, int(sec))
    return f"{sec // 3600}sa {sec % 3600 // 60:02d}dk" if sec >= 3600 else f"{sec // 60}dk {sec % 60:02d}sn"


def overall_fraction(p: dict) -> float:
    if p.get("phase") == "done":
        return 1.0
    acc = 0.0
    for key, _, share in PHASES:
        if key == p.get("phase"):
            frac = p["done"] / p["total"] if p.get("total") else 0.0
            return acc + share * frac
        acc += share
    return 0.0


def draw(fig, ax_bar, ax_loss, ax_txt, p: dict | None, progress_file: Path) -> None:
    for ax in (ax_bar, ax_loss, ax_txt):
        ax.clear()
    now = time.time()

    if not p:
        fig.suptitle("Eğitim henüz başlamadı", fontsize=15, fontweight="bold")
        ax_txt.axis("off")
        ax_txt.text(0, 0.6, f"Bekleniyor: {progress_file}\n\nMasaüstündeki 'Fine-tuning Egitimini Calistir' ile başlat.",
                    fontsize=11, va="top")
        ax_bar.axis("off"); ax_loss.axis("off")
        return

    phase = p.get("phase", "setup")
    stale = phase != "done" and now - p.get("updated", now) > 600
    title = LABELS.get(phase, phase) + ("   (10 dk'dır güncelleme yok, durmuş olabilir!)" if stale else "")
    fig.suptitle(title, fontsize=15, fontweight="bold", color="crimson" if stale else "black")

    # progress bars
    done, total = p.get("done", 0), p.get("total", 0)
    phase_frac = done / total if total else 0.0
    overall = overall_fraction(p)
    ax_bar.barh([1], [1], color="#e6e6e6"); ax_bar.barh([1], [phase_frac], color="#2b7bba")
    ax_bar.barh([0], [1], color="#e6e6e6"); ax_bar.barh([0], [overall], color="#3a9d5d")
    ax_bar.set_xlim(0, 1); ax_bar.set_yticks([0, 1], ["Toplam", "Bu aşama"]); ax_bar.set_xticks([])
    unit = "adım" if phase == "training" else "örnek"
    eta = ""
    if 0 < done < total and p.get("phase_started"):
        el = now - p["phase_started"]
        eta = f"   |   bu aşamada kalan ≈ {fmt_time(el / done * (total - done))}"
    if phase != "done" and total:
        ax_bar.text(0.5, 1, f"{done}/{total} {unit}  (%{phase_frac*100:.0f})", ha="center", va="center", fontsize=10)
    ax_bar.text(0.5, 0, f"%{overall*100:.0f}", ha="center", va="center", fontsize=10)
    ax_bar.set_title(f"Geçen süre: {fmt_time(now - p.get('started', now))}{eta}", fontsize=10, loc="left")

    # loss curve
    if p.get("loss"):
        s, l = zip(*p["loss"]); ax_loss.plot(s, l, label="eğitim loss", color="#2b7bba")
    if p.get("eval_loss"):
        s, l = zip(*p["eval_loss"]); ax_loss.plot(s, l, "o-", label="doğrulama loss", color="#d9822b")
    if p.get("loss") or p.get("eval_loss"):
        ax_loss.legend(); ax_loss.grid(alpha=.3)
        ax_loss.set_xlabel("adım"); ax_loss.set_ylabel("loss")
        last = p["loss"][-1][1] if p.get("loss") else None
        ax_loss.set_title(f"Loss (düştükçe model öğreniyor)" + (f"  –  son: {last:.3f}" if last else ""), fontsize=10)
    else:
        ax_loss.axis("off")
        ax_loss.text(0.5, 0.5, "Loss grafiği eğitim başlayınca çizilecek", ha="center", va="center", color="gray")

    # metrics text
    ax_txt.axis("off")
    lines = [gpu_stats(), ""]
    b, f = p.get("base_metrics"), p.get("finetuned_metrics")
    if b:
        lines.append(f"{'Metrik':<20}{'Base':>9}{'Eğitilmiş':>12}")
        for k, name in METRIC_NAMES.items():
            if k in b:
                fv = f"{f[k]:>12.3f}" if f and k in f else f"{'…':>12}"
                lines.append(f"{name:<20}{b[k]:>9.3f}{fv}")
    ax_txt.text(0, 1, "\n".join(lines), family="monospace", fontsize=10, va="top")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    progress_file = ROOT / "results" / ("smoke" if args.smoke else "") / "live_progress.json"

    plt.rcParams["toolbar"] = "None"
    fig = plt.figure("Deprem Asistanı – Canlı Eğitim Paneli", figsize=(10, 7.5))
    gs = fig.add_gridspec(3, 1, height_ratios=[1, 2.4, 1.6], hspace=0.45)
    ax_bar, ax_loss, ax_txt = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])

    while plt.fignum_exists(fig.number):
        try:
            p = json.loads(progress_file.read_text()) if progress_file.exists() else None
        except (json.JSONDecodeError, OSError):
            p = None
        draw(fig, ax_bar, ax_loss, ax_txt, p, progress_file)
        plt.pause(2)
    sys.exit(0)


if __name__ == "__main__":
    main()
