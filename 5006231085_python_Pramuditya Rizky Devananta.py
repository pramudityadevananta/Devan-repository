"""
EAS Matematika Finansial Derivatif
Analisis Risiko Kredit Ford Motor Company dan Valuasi Single-Name CDS
Kontrak: Federated Hermes SDG Engagement High Yield Credit Fund (penjual proteksi)
         dan Morgan Stanley (pembeli proteksi), per 31 Agustus 2026

Model mengikuti materi Minggu 14 (Zahara, 2026a):
  hazard rate konstan, premi tahunan, gagal bayar diasumsikan di tengah tahun.
    S(t) = exp(-lambda t),  q_j = S(j-1) - S(j),  D(t) = exp(-r t)
    A = sum S(j) D(j)
    B = sum 1/2 q_j D(j - 0,5)
    C = (1 - R) sum q_j D(j - 0,5)
    s* = C / (A + B),  PV_premium = s N (A + B),  PV_prot = N C

Referensi kode yang ditelusuri:
  - credule (R, github.com/blenezet/credule): bootstrap kurva kredit dan priceCDS
  - creditr (R, github.com/yanrong-stacy-song/creditr): model standar ISDA
  - QuantLib Python, contoh cds.py dengan MidPointCdsEngine
    (asumsi gagal bayar di tengah periode, sama dengan materi Minggu 14)

Cara menjalankan:  python eas_mfd_ford_cds.py
Paket: numpy, pandas, matplotlib. QuantLib opsional (pip install QuantLib).
"""
import math
from datetime import date

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 20)

# ============================================================
# 1. PARAMETER
# ============================================================
S_PASAR = 0.0149     # implied spread kontrak (149 bps)
Y_TREASURY = 0.0449  # par yield Treasury 5 tahun, pemajemukan semesteran
R = 0.40             # recovery rate
N = 10_000_000       # nosional ilustrasi (USD)
T = 5                # tenor (tahun)

r = 2 * math.log(1 + Y_TREASURY / 2)   # (1 + y/2)^2 = e^r


def judul(teks):
    print("\n" + "=" * 70 + "\n" + teks + "\n" + "=" * 70)


# ============================================================
# 2. FUNGSI MODEL MINGGU 14
# ============================================================
def S(t, lam):
    """Peluang hidup S(t) = e^(-lambda t)."""
    return math.exp(-lam * t)


def D(t, r_=r):
    """Faktor diskonto D(t) = e^(-r t)."""
    return math.exp(-r_ * t)


def komponen(lam, r_=r, R_=R, T_=T):
    """Hitung A, B, C dengan premi tahunan dan gagal bayar di tengah tahun."""
    A = B = C = 0.0
    for j in range(1, T_ + 1):
        q = S(j - 1, lam) - S(j, lam)
        A += S(j, lam) * D(j, r_)
        B += 0.5 * q * D(j - 0.5, r_)
        C += (1 - R_) * q * D(j - 0.5, r_)
    return A, B, C


def spread_wajar(lam, r_=r, R_=R, T_=T):
    A, B, C = komponen(lam, r_, R_, T_)
    return C / (A + B)


def tabel_per_tahun(lam, r_=r, R_=R, T_=T):
    baris = []
    for j in range(1, T_ + 1):
        q = S(j - 1, lam) - S(j, lam)
        baris.append({
            "j": j, "S(j)": S(j, lam), "q_j": q, "D(j)": D(j, r_),
            "S(j)D(j)": S(j, lam) * D(j, r_), "D(j-0,5)": D(j - 0.5, r_),
            "1/2 q_j D(j-0,5)": 0.5 * q * D(j - 0.5, r_),
            "(1-R) q_j D(j-0,5)": (1 - R_) * q * D(j - 0.5, r_),
        })
    return pd.DataFrame(baris)


def bisection(f, a, b, eps=1e-6):
    """Bisection: berhenti saat setengah lebar selang < eps. Mengembalikan akar dan tabel iterasi."""
    it = []
    k = 0
    while (b - a) / 2 >= eps:
        k += 1
        m = (a + b) / 2
        fm = f(m)
        it.append({"k": k, "a": a, "b": b, "lambda_m": m, "g (bps)": fm * 1e4})
        if f(a) * fm < 0:
            b = m
        else:
            a = m
    return it[-1]["lambda_m"], pd.DataFrame(it)


def secant(f, x0, x1, tol=1e-10, maks=20):
    it = [{"k": 0, "lambda_k": x0, "g (bps)": f(x0) * 1e4},
          {"k": 1, "lambda_k": x1, "g (bps)": f(x1) * 1e4}]
    for k in range(2, maks):
        x2 = x1 - f(x1) * (x1 - x0) / (f(x1) - f(x0))
        it.append({"k": k, "lambda_k": x2, "g (bps)": f(x2) * 1e4})
        x0, x1 = x1, x2
        if abs(f(x2)) * 1e4 < 1e-6:
            break
    return x1, pd.DataFrame(it)


def kalibrasi(s, r_=r, R_=R, T_=T):
    """Cari lambda sehingga s*(lambda) = s (bisection presisi tinggi)."""
    lo, hi = 1e-9, 1.0
    for _ in range(200):
        m = (lo + hi) / 2
        if spread_wajar(m, r_, R_, T_) < s:
            lo = m
        else:
            hi = m
    return (lo + hi) / 2


# ============================================================
# 3. UJI DENGAN CONTOH MATERI MINGGU 14
# ============================================================
judul("3. Uji implementasi dengan contoh materi Minggu 14")
for lam_, r_, R_ in [(0.02, 0.05, 0.40), (0.03, 0.07, 0.30)]:
    A_, B_, C_ = komponen(lam_, r_, R_)
    print(f"lambda={lam_}, r={r_}, R={R_:.0%}: A={A_:.6f}, B={B_:.6f}, C={C_:.6f}, "
          f"s*={C_ / (A_ + B_) * 1e4:.2f} bps")

# ============================================================
# 4. KALIBRASI HAZARD RATE
# ============================================================
judul("4. Kalibrasi hazard rate")
g = lambda lam: spread_wajar(lam) - S_PASAR
print(f"r = 2 ln(1 + {Y_TREASURY}/2) = {r:.6f}")
print(f"Tebakan credit triangle s/(1 - R) = {S_PASAR / (1 - R):.6f}")
n_iter = math.ceil(math.log2(0.1 / 1e-6)) - 1
print(f"Jumlah iterasi bisection n = ceil(log2(0,1/1e-6)) - 1 = {n_iter}")
lam_bis, tab_bis = bisection(g, 0.0, 0.1)
print(tab_bis.to_string(index=False, float_format=lambda v: f"{v:.7f}"))
lam_sec, tab_sec = secant(g, 0.01, 0.05)
print(tab_sec.to_string(index=False, float_format=lambda v: f"{v:.10f}"))
lam = lam_sec
print(f"\nlambda hasil kalibrasi = {lam:.6f}")

# ============================================================
# 5. VALUASI CDS
# ============================================================
judul("5. Valuasi CDS (N = USD 10 juta, T = 5 tahun)")
tab_thn = tabel_per_tahun(lam)
print(tab_thn.to_string(index=False, float_format=lambda v: f"{v:.5f}"))
A, B, C = komponen(lam)
s_star = C / (A + B)
pv_prem = S_PASAR * N * (A + B)
pv_prot = N * C
PD5 = 1 - S(5, lam)
EL = PD5 * (1 - R) * N
print(f"A = {A:.5f}, B = {B:.5f}, C = {C:.6f}, A + B = {A + B:.6f}")
print(f"s* = C/(A+B) = {s_star:.6f} = {s_star * 1e4:.1f} bps")
print(f"PV_premium = {pv_prem:,.0f}   PV_prot = {pv_prot:,.0f}")
print(f"PD(5) = {PD5:.2%}   EL = {EL:,.0f}   premi per tahun = {S_PASAR * N:,.0f}")

# ============================================================
# 6. VERSI KONTINU: INTEGRAL KAKI PROTEKSI PER SELANG TAHUN
# ============================================================
judul("6. Versi kontinu: integral kaki proteksi dan EL per selang")


def pv_prot_kontinu(a, b, lam_, R_, r_=r):
    k = lam_ + r_
    return N * (1 - R_) * lam_ / k * (math.exp(-k * a) - math.exp(-k * b))


kolom = {}
for R_ in (0.40, 0.45, 0.50):
    lam_R = kalibrasi(S_PASAR, R_=R_)          # spread tetap 149 bps
    pv = [pv_prot_kontinu(j - 1, j, lam_R, R_) for j in range(1, 6)]
    el = [N * (1 - R_) * (S(j - 1, lam_R) - S(j, lam_R)) for j in range(1, 6)]
    kolom[f"R={R_:.0%} PV"] = pv + [sum(pv)]
    kolom[f"R={R_:.0%} EL"] = el + [sum(el)]
tab_int = pd.DataFrame(kolom, index=["0-1", "1-2", "2-3", "3-4", "4-5", "Total"])
print(tab_int.round(0).to_string())
print(f"Spread wajar kontinu lambda(1 - R) = {lam * (1 - R) * 1e4:.1f} bps")
print(f"Anuitas kontinu (1 - e^-(lambda+r)T)/(lambda+r) = {(1 - math.exp(-(lam + r) * 5)) / (lam + r):.4f}")

# ============================================================
# 7. VALIDASI TERHADAP NILAI PASAR KONTRAK
# ============================================================
judul("7. Validasi terhadap nilai pasar kontrak (USD 29.007)")
TGL_VAL = date(2026, 8, 31)
C_KUPON, N_KONTRAK, MV_LAPORAN = 0.05, 184_000, 29_007

# jadwal triwulanan tanggal 20 Mar/Jun/Sep/Des sampai 20 Desember 2031
jadwal = []
d = date(2026, 9, 20)
while d <= date(2031, 12, 20):
    jadwal.append(d)
    m = d.month + 3
    d = date(d.year + (m > 12), m - 12 if m > 12 else m, 20)


def kaki_jadwal(lam_):
    """A + B dan C pada jadwal kontrak: t = hari/365, fraksi tahun = hari/360 (aktual/360)."""
    ab = c = 0.0
    t_prev, d_prev = 0.0, TGL_VAL
    for d in jadwal:
        t = (d - TGL_VAL).days / 365
        frac = (d - d_prev).days / 360
        dS = S(t_prev, lam_) - S(t, lam_)
        Dm = D((t_prev + t) / 2)
        ab += frac * S(t, lam_) * D(t) + 0.5 * frac * dS * Dm
        c += (1 - R) * dS * Dm
        t_prev, d_prev = t, d
    return ab, c


lo, hi = 1e-9, 1.0
for _ in range(200):
    m = (lo + hi) / 2
    ab, c = kaki_jadwal(m)
    lo, hi = (m, hi) if c / ab < S_PASAR else (lo, m)
lam_q = (lo + hi) / 2
ab_q, _ = kaki_jadwal(lam_q)
faktor = (C_KUPON - S_PASAR) * N_KONTRAK
validasi = pd.DataFrame({
    "Pendekatan": ["Model tahunan Minggu 14 (T = 5)", f"Jadwal kontrak ({len(jadwal)} pembayaran)"],
    "A + B": [A + B, ab_q],
    "Nilai model": [faktor * (A + B), faktor * ab_q],
})
validasi["Selisih"] = validasi["Nilai model"] / MV_LAPORAN - 1
print(f"(c - s)N = {faktor:,.1f}; lambda jadwal kontrak = {lam_q:.6f}")
print(validasi.to_string(index=False, float_format=lambda v: f"{v:,.4f}"))

# ============================================================
# 8. PD PERINGKAT DAN SPREAD WAJAR SETARA
# ============================================================
judul("8. PD 5 tahun historis per peringkat dan spread wajar setara")
pd_hist = {"BBB-": 0.0240, "BB+": 0.0290, "BB": 0.0505, "BB-": 0.0828,
           "Rata-rata investment grade": 0.0077, "Rata-rata speculative grade": 0.1364}
rows = []
for nama, p in pd_hist.items():
    l_ = -math.log(1 - p) / 5
    rows.append({"Sumber": nama, "PD 5 tahun": p, "lambda": l_, "s* (bps)": spread_wajar(l_) * 1e4})
tab_rat = pd.DataFrame(rows)
print(tab_rat.to_string(index=False, float_format=lambda v: f"{v:.6f}"))

# ============================================================
# 9. HARGA OBLIGASI FORD 7,45% 2031 DAN BASIS
# ============================================================
judul("9. Persamaan kupon obligasi dan basis CDS terhadap obligasi")
KUPON = 7.45 / 2
tgl_kupon = [date(2027, 1, 16)] + [date(yy, mm, 16) for yy in range(2027, 2032) for mm in (7, 1)
                                   if date(2027, 1, 16) < date(yy, mm, 16) <= date(2031, 7, 16)]
tgl_kupon = sorted(set(tgl_kupon))
BUNGA_BERJALAN = KUPON * 45 / 180        # 16 Juli s.d. 31 Agustus, konvensi 30/360
HARGA_PASAR = 107.598


def harga_obligasi(lam_, detail=False):
    t_prev, pv_c, pv_rec, rinci = 0.0, 0.0, 0.0, []
    for i, d in enumerate(tgl_kupon, 1):
        t = (d - TGL_VAL).days / 365
        dS = S(t_prev, lam_) - S(t, lam_)
        c_i = KUPON * S(t, lam_) * D(t)
        rec_i = R * 100 * dS * D((t_prev + t) / 2)
        pv_c += c_i
        pv_rec += rec_i
        rinci.append({"i": i, "tanggal": d.isoformat(), "t_i": t, "S(t_i)": S(t, lam_),
                      "D(t_i)": D(t), "PV kupon": c_i, "S(t_i-1)-S(t_i)": dS, "PV recovery": rec_i})
        t_prev = t
    pv_pokok = 100 * S(t_prev, lam_) * D(t_prev)
    kotor = pv_c + pv_pokok + pv_rec
    hasil = {"PV kupon": pv_c, "PV pokok": pv_pokok, "PV recovery": pv_rec,
             "harga kotor": kotor, "harga bersih": kotor - BUNGA_BERJALAN}
    return (hasil, pd.DataFrame(rinci)) if detail else hasil


lo, hi = 1e-9, 0.5
for _ in range(200):
    m = (lo + hi) / 2
    lo, hi = (m, hi) if harga_obligasi(m)["harga bersih"] > HARGA_PASAR else (lo, m)
lam_obl = (lo + hi) / 2
tab_obl = pd.DataFrame({"lambda = 0": harga_obligasi(0.0), f"lambda = {lam:.6f}": harga_obligasi(lam),
                        f"lambda = {lam_obl:.6f}": harga_obligasi(lam_obl)})
print(tab_obl.round(3).to_string())
_, rinci_obl = harga_obligasi(lam, detail=True)
print(rinci_obl.to_string(index=False, float_format=lambda v: f"{v:.5f}"))
spread_obl = 0.0564 - Y_TREASURY
lam_spread_obl = kalibrasi(spread_obl)
print(f"lambda dari harga obligasi = {lam_obl:.6f}, PD5 = {1 - S(5, lam_obl):.2%}, s* = {spread_wajar(lam_obl) * 1e4:.1f} bps")
print(f"Spread obligasi = {spread_obl * 1e4:.0f} bps, basis = {S_PASAR * 1e4:.0f} - {spread_obl * 1e4:.0f} = "
      f"{(S_PASAR - spread_obl) * 1e4:+.0f} bps")

tab_rat = pd.concat([tab_rat, pd.DataFrame([
    {"Sumber": "Harga obligasi Ford 7,45% 2031", "PD 5 tahun": 1 - S(5, lam_obl), "lambda": lam_obl,
     "s* (bps)": spread_wajar(lam_obl) * 1e4},
    {"Sumber": "Spread obligasi 115 bps", "PD 5 tahun": 1 - S(5, lam_spread_obl), "lambda": lam_spread_obl,
     "s* (bps)": spread_obl * 1e4},
    {"Sumber": "Kontrak CDS 149 bps", "PD 5 tahun": PD5, "lambda": lam, "s* (bps)": s_star * 1e4},
])], ignore_index=True)
print("\nPembanding PD 5 tahun dari semua sumber:")
print(tab_rat.to_string(index=False, float_format=lambda v: f"{v:.6f}"))

# ============================================================
# 10. SENSITIVITAS RECOVERY RATE 40% SAMPAI 50%
# ============================================================
judul("10. Sensitivitas recovery rate")
PREMI_DIBAYAR = 2 * S_PASAR * N + 0.5 * S_PASAR * N   # skenario gagal bayar t = 2,5
cara_a, cara_b = [], []
for R_pct in range(40, 51):
    R_ = R_pct / 100
    l_ = kalibrasi(S_PASAR, R_=R_)                    # cara A: spread tetap
    A_, B_, C_ = komponen(l_, R_=R_)
    integral = pv_prot_kontinu(0, 5, l_, R_)
    cara_a.append({"R": R_, "lambda": l_, "PD5": 1 - S(5, l_), "N(1-R)": N * (1 - R_),
                   "EL": (1 - S(5, l_)) * (1 - R_) * N, "A+B": A_ + B_, "C": C_,
                   "PV prot diskret": N * C_, "PV prot integral": integral,
                   "Efektivitas": 1 - PREMI_DIBAYAR / (N * (1 - R_))})
    A_, B_, C_ = komponen(lam, R_=R_)                 # cara B: lambda tetap
    s_b = C_ / (A_ + B_)
    cara_b.append({"R": R_, "s* (bps)": s_b * 1e4, "Premi/tahun": s_b * N, "PV prot": N * C_})
tab_a, tab_b = pd.DataFrame(cara_a), pd.DataFrame(cara_b)
print(tab_a.to_string(index=False, float_format=lambda v: f"{v:,.6f}"))
print(tab_b.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))

# ============================================================
# 11. SKENARIO LINDUNG NILAI DAN EFEKTIVITAS
# ============================================================
judul("11. Skenario lindung nilai")
premi = S_PASAR * N
pv_premi_tanpa_default = premi * sum(D(j) for j in range(1, 6))
rugi_cds = PREMI_DIBAYAR
E = 1 - rugi_cds / (N * (1 - R))
print(f"A. Tidak ada credit event: premi nominal {5 * premi:,.0f}, nilai kini {pv_premi_tanpa_default:,.0f}")
print(f"B. Gagal bayar t = 2,5: kerugian bersih dengan CDS {rugi_cds:,.0f}, efektivitas {E:.1%}")
S5 = [S(j, lam) for j in range(6)]
nilai = [(S5[j - 1] - S5[j], premi * (j - 0.5)) for j in range(1, 6)] + [(S5[5], 5 * premi)]
mu = sum(w * x for w, x in nilai)
sd_cds = math.sqrt(sum(w * (x - mu) ** 2 for w, x in nilai))
sd_tanpa = N * (1 - R) * math.sqrt(PD5 * (1 - PD5))
print(f"SD tanpa CDS = {sd_tanpa:,.0f}, SD dengan CDS = {sd_cds:,.0f}, penurunan {1 - sd_cds / sd_tanpa:.1%}")
print(f"Ekspektasi biaya dengan CDS = {mu:,.0f} vs EL tanpa lindung nilai {EL:,.0f}")
rugi_obl = (HARGA_PASAR / 100 - R) * N
print(f"Eksposur obligasi harga {HARGA_PASAR}: efektivitas {1 - (rugi_obl - N * (1 - R) + rugi_cds) / rugi_obl:.1%}")

# ============================================================
# 12. RIWAYAT KONTRAK (CREDIT TRIANGLE)
# ============================================================
judul("12. Riwayat kontrak dan PD credit triangle")
riwayat = pd.DataFrame({"tanggal": ["28 Feb 2025", "30 Nov 2025", "28 Feb 2026", "31 Agu 2026"],
                        "spread": [0.0179, 0.0161, 0.0155, 0.0149]})
riwayat["lambda = s/(1-R)"] = riwayat["spread"] / (1 - R)
riwayat["PD 5 tahun"] = 1 - np.exp(-5 * riwayat["lambda = s/(1-R)"])
print(riwayat.to_string(index=False, float_format=lambda v: f"{v:.5f}"))

# ============================================================
# 13. SKOR PESTLE
# ============================================================
judul("13. Skor PESTLE")
pestle = pd.DataFrame({"faktor": ["Politik", "Ekonomi", "Sosial", "Teknologi", "Legal", "Lingkungan"],
                       "skor": [100, 100, 33, 67, 33, 33],
                       "bobot": [0.20, 0.25, 0.15, 0.20, 0.10, 0.10]})
print(f"Rata-rata sederhana = {pestle.skor.mean():.1f}%, berbobot = {(pestle.skor * pestle.bobot).sum():.2f}%")

# ============================================================
# 14. GRAFIK
# ============================================================
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].plot(tab_a["R"] * 100, tab_a["PD5"] * 100, marker="o")
ax[0].set(xlabel="Recovery rate R (%)", ylabel="PD 5 tahun (%)", title="Cara A: spread tetap 149 bps")
ax[1].plot(tab_b["R"] * 100, tab_b["s* (bps)"], marker="o", color="tab:orange")
ax[1].set(xlabel="Recovery rate R (%)", ylabel="s* (bps)", title=f"Cara B: lambda tetap {lam:.6f}")
for a_ in ax:
    a_.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("sensitivitas_recovery.png", dpi=200)

fig, ax = plt.subplots(figsize=(7, 3.8))
lbl = list(tab_rat["Sumber"])
ax.bar(range(len(lbl)), tab_rat["PD 5 tahun"] * 100, color=["#9ecae1"] * 6 + ["#3182bd"] * 3)
ax.set_xticks(range(len(lbl)), [x.replace(" ", "\n", 2) for x in lbl], fontsize=7)
ax.set_ylabel("PD 5 tahun (%)")
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig("pd_pembanding.png", dpi=200)
print("\nGrafik disimpan: sensitivitas_recovery.png, pd_pembanding.png")

# ============================================================
# 15. CEK SILANG DENGAN QUANTLIB (OPSIONAL)
# ============================================================
judul("15. Cek silang dengan QuantLib MidPointCdsEngine (opsional)")
try:
    import QuantLib as ql

    hari_ini = ql.Date(31, 8, 2026)
    ql.Settings.instance().evaluationDate = hari_ini
    dc = ql.Actual365Fixed()
    kurva_bunga = ql.YieldTermStructureHandle(ql.FlatForward(hari_ini, r, dc, ql.Continuous))
    kurva_hazard = ql.DefaultProbabilityTermStructureHandle(ql.FlatHazardRate(hari_ini, ql.QuoteHandle(ql.SimpleQuote(lam)), dc))
    jadwal_ql = ql.Schedule(hari_ini, ql.Date(31, 8, 2031), ql.Period(ql.Annual), ql.NullCalendar(),
                            ql.Unadjusted, ql.Unadjusted, ql.DateGeneration.Forward, False)
    cds = ql.CreditDefaultSwap(ql.Protection.Buyer, N, S_PASAR, jadwal_ql, ql.Unadjusted, dc)
    cds.setPricingEngine(ql.MidPointCdsEngine(kurva_hazard, R, kurva_bunga))
    print(f"QuantLib fair spread = {cds.fairSpread() * 1e4:.2f} bps (model Minggu 14: {s_star * 1e4:.2f} bps)")
    print(f"QuantLib PV kaki proteksi = {abs(cds.defaultLegNPV()):,.0f} (model Minggu 14: {pv_prot:,.0f})")
except ImportError:
    print("QuantLib belum terpasang. Jalankan: pip install QuantLib")
