"""Buat ulang grafik data di Bab 4 skripsi: Gambar 4.4, 4.5, 4.6, 4.7, 4.13, 4.14.

Gambar 4.8 dibuat oleh visualize_clusters.py, Gambar 4.9 sampai 4.12 dari
visualize_comparison.py (lihat run_all.sh). Diagram alur tidak berisi data.

Pakai:
    dino-env/bin/python generate_figures.py [--out figures] [--dpi 300]
"""
import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

S16 = "outputs_lama_vitb16_20261127_210308"  # hasil ViT-S/16 (nama folder memang menyesatkan)
B16 = "outputs_lama_vitb16_20261123_120108"  # hasil ViT-B/16
SUB = "clusters/resized_256x256"

# Tabel 4.35. Tidak ada skrip evaluasi di repo, jadi nilainya disalin dari skripsi.
# shortcut: konstanta, ganti dengan hitungan sklearn bila label acuan sudah dibakukan.
METRIK_EKSTERNAL = [
    ("Purity", 0.6003, 0), ("Homogeneity", 0.5754, 0), ("Completeness", 0.5851, 0),
    ("V-measure", 0.5802, 0), ("NMI", 0.5802, 0),
    ("ARI", 0.3321, 1), ("Fowlkes-Mallows", 0.3845, 1),
]

BIRU, BIRU_MUDA, ORANYE, ABU = "#267CE0", "#9DC1EE", "#F37433", "#B9B9B9"
TEKS, TICK, GRID = "#1a1a1a", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "font.size": 11, "text.color": TEKS, "axes.labelcolor": TEKS,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#888888", "xtick.color": TICK, "ytick.color": TICK,
    "axes.axisbelow": True,
})


def id_num(x, nd=None):
    """Format angka Indonesia: koma desimal, titik ribuan."""
    s = f"{x:,.{nd}f}" if nd is not None else f"{x:,}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def sumbu_koma(ax, axis="y"):
    fmt = FuncFormatter(lambda v, _: id_num(v, 0 if float(v).is_integer() and abs(v) >= 5 else
                                             (1 if round(v * 10) == v * 10 else 2)))
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def baca_iterasi(folder):
    """Baris tabel PERBANDINGAN_SESSION.md -> list dict per iterasi."""
    pola = re.compile(r"^\|\s*(\d+)\s*\|.*?\*\*(\d+)\*\*\s*\|\s*(\d+)\s*\(([\d.]+)%\)\s*\|\s*\*\*([\d.]+)\*\*\s*\|\s*([\d.]+)\s*\|")
    out = []
    for baris in (Path(folder) / "PERBANDINGAN_SESSION.md").read_text().splitlines():
        m = pola.match(baris)
        if m:
            out.append(dict(it=int(m[1]), klaster=int(m[2]), outlier=float(m[4]),
                            dbcv=float(m[5]), sil=float(m[6])))
    assert len(out) == 10, f"{folder}: {len(out)} iterasi terbaca, harusnya 10"
    return out


def jenis(nama):
    """Nama berkas -> jenis patung (varian BLM/New/ganti dan nomor digabung)."""
    n = re.sub(r"\.\w+$", "", nama)
    n = re.split(r"_(?:side|top|front|back)", n)[0]
    n = re.sub(r"\s*(sl\(\d+\)|img blm)", "", n, flags=re.I)
    n = re.sub(r"\d+$", "", n).strip()
    n = re.sub(r"(?i)\s*-_ ganti|\s*New|BLM$", "", n).strip()
    if n == "Dewa Ganesha":
        n = "Ganesha"
    for p in ("Pengapit", "Penabuh", "Wanara", "Tualen"):
        if n.startswith(p):
            return p
    return {"PUnakawan": "Punakawan", "PaksiSInga": "Paksi Singa"}.get(n, n)


def baca_klaster(folder):
    d = Path(folder)
    with open(d / SUB / "cluster_assignments_hdbscan.csv") as f:
        lab = [int(r["cluster"]) for r in csv.DictReader(f)]
    fn = json.load(open(d / "features/resized_256x256/metadata.json"))["filenames"]
    assert len(lab) == len(fn)
    return lab, [jenis(x) for x in fn]


def simpan(fig, out, nama, dpi):
    fig.savefig(Path(out) / nama, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("ok", nama)


def gambar_4_4(it, out, dpi):
    x = [r["it"] for r in it]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for kunci, warna, nama in (("sil", ORANYE, "Silhouette"), ("dbcv", BIRU, "DBCV")):
        y = [r[kunci] for r in it]
        ax.plot(x, y, color=warna, lw=2.2, marker="o", ms=5, mec="white", mew=1, label=f"{nama} Score")
        ax.text(x[-1] + 0.35, y[-1] + (0.0 if kunci == "sil" else 0.007), nama, va="center")
    best = max(it, key=lambda r: r["dbcv"])
    ax.annotate(f"DBCV tertinggi\n(iterasi ke-{best['it']}, {id_num(best['dbcv'], 4)})",
                (best["it"], best["dbcv"]), (best["it"] + 0.9, best["dbcv"] + 0.006),
                color=TICK, fontsize=10, arrowprops=dict(arrowstyle="-", color=TICK, lw=0.8))
    akhir = it[-1]
    ax.plot(akhir["it"], akhir["dbcv"], "o", ms=14, mfc="none", mec=TEKS, mew=1.6)
    ax.annotate(f"Hasil akhir\n(iterasi ke-{akhir['it']}, DBCV {id_num(akhir['dbcv'], 4)})",
                (akhir["it"], akhir["dbcv"]), (6.7, 0.567),
                fontsize=10, arrowprops=dict(arrowstyle="-", color=TICK, lw=0.8))
    ax.set_xticks(x); ax.set_xlim(0.5, 11.2); ax.set_ylim(0.56, 0.67)
    ax.set_xlabel("Iterasi"); ax.set_ylabel("Skor")
    ax.yaxis.grid(True, color=GRID); sumbu_koma(ax)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    simpan(fig, out, "gambar_4_4_dbcv_silhouette_iterasi.png", dpi)


def gambar_4_5(it, out, dpi):
    x = [r["it"] for r in it]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.1))
    for ax, kunci, judul, nd in zip(axes, ("klaster", "outlier"), ("Jumlah klaster", "Rasio outlier (%)"), (0, 2)):
        v = [r[kunci] for r in it]
        ax.bar(x, v, width=0.66, color=[BIRU_MUDA] * 9 + [BIRU], ec="white")
        for xi, vi in zip(x, v):
            ax.text(xi, vi + max(v) * 0.02, id_num(vi, nd), ha="center", fontsize=9)
        ax.set_xticks(x); ax.set_title(judul); ax.set_xlabel("Iterasi")
        ax.set_ylim(0, max(v) * 1.15); ax.yaxis.grid(True, color=GRID, ls="--")
    fig.text(0.5, -0.02, "Batang biru tua = iterasi ke-10 (hasil akhir)", ha="center", color=TICK, fontsize=10)
    fig.tight_layout()
    simpan(fig, out, "gambar_4_5_klaster_outlier_iterasi.png", dpi)


def gambar_4_6(lab, out, dpi):
    c = Counter(lab)
    ids = sorted(k for k in c if k != -1)
    nama = [f"K{k}" for k in ids] + ["Outlier"]
    nilai = [c[k] for k in ids] + [c[-1]]
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.bar(range(len(nilai)), nilai, width=0.66, color=[BIRU] * len(ids) + [ABU])
    for i, v in enumerate(nilai):
        ax.text(i, v + 15, id_num(v), ha="center", va="bottom", rotation=90, fontsize=9)
    ax.set_xticks(range(len(nilai))); ax.set_xticklabels(nama, rotation=90)
    ax.set_ylabel("Jumlah citra"); ax.set_ylim(0, max(nilai) * 1.2)
    ax.yaxis.grid(True, color=GRID)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: id_num(int(v))))
    simpan(fig, out, "gambar_4_6_anggota_per_klaster.png", dpi)


def gambar_4_7(lab, tipe, out, dpi):
    d = defaultdict(Counter)
    for l, t in zip(lab, tipe):
        if l != -1:
            d[l][t] += 1
    ids = sorted(d)
    dom = [(d[k].most_common(1)[0][0], round(100 * d[k].most_common(1)[0][1] / sum(d[k].values()))) for k in ids]
    tinggi = sum(p >= 75 for _, p in dom)
    fig, ax = plt.subplots(figsize=(6, 5.4))
    for i, (t, p) in enumerate(dom):
        ax.barh(i, p, height=0.62, color=BIRU if p >= 75 else ABU)
        ax.text(p + 1.5, i, f"{t} {p}%", va="center")
    ax.axvline(75, color=TICK, ls="--", lw=1.2)
    ax.text(75, -0.9, "batas 75%", ha="center", color=TICK, fontsize=10)
    ax.set_yticks(range(len(ids))); ax.set_yticklabels([f"Klaster {k}" for k in ids])
    ax.invert_yaxis(); ax.set_xlim(0, 130); ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Persentase jenis patung dominan (%)"); ax.xaxis.grid(True, color=GRID)
    ax.barh([], [])
    h = [plt.Rectangle((0, 0), 1, 1, color=BIRU), plt.Rectangle((0, 0), 1, 1, color=ABU)]
    ax.legend(h, [f"Dominasi ≥ 75% ({tinggi} klaster)", f"Dominasi < 75% ({len(ids) - tinggi} klaster)"],
              loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
    simpan(fig, out, "gambar_4_7_jenis_dominan_per_klaster.png", dpi)
    return tinggi


def gambar_4_13(s, b, out, dpi):
    rata = lambda it, k: sum(r[k] for r in it) / len(it)
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.8), gridspec_kw=dict(width_ratios=[2, 1, 1.15]))
    ax = axes[0]
    for j, (kunci, grup) in enumerate((("dbcv", 0), ("sil", 1))):
        for off, it, warna in ((-0.19, s, BIRU), (0.19, b, ORANYE)):
            v = rata(it, kunci)
            ax.bar(j + off, v, width=0.38, color=warna, ec="white")
            ax.text(j + off, v + 0.02, id_num(v, 4), ha="center", rotation=90, fontsize=9)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["DBCV", "Silhouette"]); ax.set_ylim(0, 1.0)
    ax.set_title("Rata-rata skor"); ax.yaxis.grid(True, color=GRID); sumbu_koma(ax)
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=BIRU), plt.Rectangle((0, 0), 1, 1, color=ORANYE)],
              ["ViT-S/16", "ViT-B/16"], loc="upper left", frameon=False, fontsize=10)
    ax = axes[1]
    for j, (it, warna) in enumerate(((s, BIRU), (b, ORANYE))):
        v = rata(it, "outlier"); ax.bar(j, v, width=0.5, color=warna, ec="white")
        ax.text(j, v + 0.1, id_num(v, 2), ha="center")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["S/16", "B/16"]); ax.set_ylim(0, 7)
    ax.set_title("Outlier (%)"); ax.yaxis.grid(True, color=GRID)
    ax = axes[2]
    for j, (it, warna) in enumerate(((s, BIRU), (b, ORANYE))):
        k = [r["klaster"] for r in it]
        ax.plot([j, j], [min(k), max(k)], color=warna, lw=9, solid_capstyle="round")
        ax.plot(j, sum(k) / len(k), "o", ms=9, mfc="white", mec=TEKS, mew=1.8)
        ax.text(j + 0.2, sum(k) / len(k), f"{min(k)}–{max(k)}\nrata-rata {id_num(sum(k) / len(k), 1)}",
                va="center", fontsize=9.5)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["S/16", "B/16"]); ax.set_xlim(-0.5, 2.1); ax.set_ylim(0, 25)
    ax.set_title("Jumlah klaster"); ax.yaxis.grid(True, color=GRID)
    fig.tight_layout()
    simpan(fig, out, "gambar_4_13_perbandingan_vit_s_b.png", dpi)


def gambar_4_14(out, dpi):
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for i, (nama, v, grup) in enumerate(METRIK_EKSTERNAL):
        ax.barh(i, v, height=0.56, color=ORANYE if grup else BIRU)
        ax.text(v + 0.015, i, id_num(v, 4), va="center")
    ax.set_yticks(range(len(METRIK_EKSTERNAL))); ax.set_yticklabels([m[0] for m in METRIK_EKSTERNAL], fontsize=12)
    ax.invert_yaxis(); ax.set_xlim(0, 1); ax.set_xlabel("Nilai (0–1)")
    ax.xaxis.grid(True, color=GRID); sumbu_koma(ax, "x")
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=BIRU), plt.Rectangle((0, 0), 1, 1, color=ORANYE)],
              ["Berbasis label/informasi", "Berbasis pasangan citra"], loc="lower right", frameon=False, fontsize=10)
    simpan(fig, out, "gambar_4_14_metrik_eksternal.png", dpi)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--s16", default=S16, help="folder hasil ViT-S/16")
    ap.add_argument("--b16", default=B16, help="folder hasil ViT-B/16")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--dpi", type=int, default=300)
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)

    it_s, it_b = baca_iterasi(a.s16), baca_iterasi(a.b16)
    lab, tipe = baca_klaster(a.s16)
    # Pemeriksaan terhadap angka yang tertulis di skripsi: gagal keras bila data berubah.
    assert it_s[-1]["klaster"] == 21 and Counter(lab)[-1] == 457 and len(lab) == 10052

    gambar_4_4(it_s, a.out, a.dpi)
    gambar_4_5(it_s, a.out, a.dpi)
    gambar_4_6(lab, a.out, a.dpi)
    assert gambar_4_7(lab, tipe, a.out, a.dpi) == 12
    gambar_4_13(it_s, it_b, a.out, a.dpi)
    gambar_4_14(a.out, a.dpi)
