# Kullanım (depo kökünden): .venv/bin/python -m model.esik_analizi onek2_etiketli onek2_A
"""Eşik seçiminin maliyeti: her katta (a) doğrulamada seçilen eşik, (b) testte
yanlış alarmı %3'te tutan 'kâhin' eşik. (b) modelin ayırt etme gücünü, (a)-(b)
farkı eşik seçiminin kaybını gösterir."""
import json, sys, warnings
import numpy as np
warnings.filterwarnings("ignore")
from model import ortak, taban

kayitlar = ortak.yukle()
idk = {r["id"]: r for r in kayitlar}

def kat_ozet(test_k, puanlar, esik_dog):
    tepe = np.array([p.max() for p in puanlar])
    y = np.array([r["etiket"] for r in test_k])
    zor = np.array([r["grup"] == "zor_normal" for r in test_k])
    kahin = ortak.esik_sec(test_k, puanlar)  # testte YA-zor <= %3
    def yak(e): return float((tepe[y == 1] >= e).mean())
    def ya(e): return float((tepe[zor] >= e).mean())
    poz, neg = tepe[y == 1], tepe[zor]
    auc = float(((poz[:, None] > neg[None, :]).sum() + 0.5 * (poz[:, None] == neg[None, :]).sum()) / (len(poz) * len(neg)))
    return yak(esik_dog), ya(esik_dog), yak(kahin), ya(kahin), auc

def yaz(ad, satirlar):
    print(f"\n{ad}")
    print("  kat | seçilen eşikle: yakalama  YA-zor | kâhin eşikle: yakalama  YA-zor | tepe puan AUC (dolandırıcılık vs zor normal)")
    for f, s in enumerate(satirlar):
        print(f"   {f}  |            %{100*s[0]:5.1f}  %{100*s[1]:4.1f} |          %{100*s[2]:5.1f}  %{100*s[3]:4.1f} | {s[4]:.3f}")
    o = np.mean(satirlar, axis=0)
    print(f"  ort |            %{100*o[0]:5.1f}  %{100*o[1]:4.1f} |          %{100*o[2]:5.1f}  %{100*o[3]:4.1f} | {o[4]:.3f}")

# Dil modeli: kayıtlı kat puanları
for klasor in sys.argv[1:]:
    sat = []
    for f in range(ortak.KAT_SAYISI):
        k = json.load(open(f"sonuclar/dil_katlar/{klasor}/kat{f}.json"))
        t = [idk[i] for i in k["puanlar"]]
        sat.append(kat_ozet(t, [np.array(p) for p in k["puanlar"].values()], k["esik"]))
    yaz(f"Dil modeli {klasor}", sat)

# Taban: sabit ayar onek2/A/C=8 ile her katı yeniden eğit
ayar = ("onek2", "A", 8.0)
sat = []
for f in range(ortak.KAT_SAYISI):
    e, d, t = ortak.kat_ayir(kayitlar, f)
    m = taban.egit(e, ayar)
    _, esik = taban.dogrulamada_olc(m, ayar, d)
    sat.append(kat_ozet(t, ortak.akis_puanlari(t, taban.puanlayici(m, "A"), "A"), esik))
yaz("Taban onek2/A/C=8", sat)

# Donmuş dil modeli + LR: kayıtlı vektörlerden kat kat yeniden kur
from model import gomme
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
for bicim in ["A", "etiketli"]:
    vektor, indeks = gomme.gommeleri_cikar(kayitlar, bicim, None)
    sat = []
    for f in range(ortak.KAT_SAYISI):
        e, d, t = ortak.kat_ayir(kayitlar, f)
        X_idx, y = gomme.egitim_satirlari(e, indeks)
        en_iyi = None
        for C in gomme.C_DEGERLERI:
            s = make_pipeline(StandardScaler(), LogisticRegression(alpha=1.0 / C, max_iter=5000)).fit(vektor[X_idx], y)
            p = gomme.akis(d, vektor, indeks, s)
            es = ortak.esik_sec(d, p)
            a = ortak.degerlendir(d, p, es)["akis"]
            an = (a["talepten_once_veya_aninda"]["oran"], a["yakalama"]["oran"])
            if en_iyi is None or an > en_iyi[0]:
                en_iyi = (an, s, es)
        _, s, es = en_iyi
        sat.append(kat_ozet(t, gomme.akis(t, vektor, indeks, s), es))
    yaz(f"Donmuş dil modeli + LR {bicim}", sat)
