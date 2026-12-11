"""Konuşma puanı + ağ verisi puanının birleşimi.

Üç sistem aynı katlarla karşılaştırılır:
  metin     : yalnız konuşma içeriği (taban model)
  ag        : yalnız ağ verisi (LightGBM); arama başlarken hazırdır, konuşma
              boyunca değişmez
  birlesik  : her turda konuşma puanı + ağ puanı, lojistik regresyonla

Ağ verisi benzetimdir (veri/ag.py); iki varsayım setiyle (temel, kötümser)
ayrı ayrı ölçülür.

Yöntem (her dış kat için, test katı en sonda bir kez puanlanır):
  1. Test dışı 5 katta iç çapraz doğrulama: konuşma ve ağ modellerinin kat
     dışı puanları.
  2. Birleştirme modeli bu kat dışı puanlarla eğitilir; eşik yine kat dışı
     birleşik puanlardan seçilir (zor normalde yanlış alarm en çok %3).
  3. Konuşma ve ağ modelleri 5 katın tamamıyla yeniden eğitilir, test katı
     puanlanır.

Kullanım (depo kökünden):
    .venv/bin/python -m model.birlesik                # değerlendirme + demo paketi
    .venv/bin/python -m model.birlesik --yalniz-demo  # yalnızca demo paketi (~2 dk)
"""

import argparse
import json
import time

import joblib
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from model import ortak, taban
from veri import ag

VARSAYIMLAR = ["temel", "kotumser"]


def ag_modeli():
    return LGBMClassifier(
        n_estimators=300,
        learning_rate=0.03,
        num_leaves=15,
        min_child_samples=20,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=4,
        verbose=-1,
    )


def ag_egit(kayitlar, varsayim):
    m = ag_modeli()
    m.fit(ag.ozellik_matrisi(kayitlar, varsayim), [r["etiket"] for r in kayitlar])
    return m


def ag_puan(m, kayitlar, varsayim):
    """Ham puan (logit)."""
    return m.predict(ag.ozellik_matrisi(kayitlar, varsayim), raw_score=True)


def ag_kat_disi(kayitlar, kat, varsayim):
    """Her iç kat, kalan iç katlarla eğitilen ağ modeliyle puanlanır."""
    puan = {}
    for j in sorted({kat[r["tohum_id"]] for r in kayitlar}):
        egitim = [r for r in kayitlar if kat[r["tohum_id"]] != j]
        hedef = [r for r in kayitlar if kat[r["tohum_id"]] == j]
        for r, p in zip(hedef, ag_puan(ag_egit(egitim, varsayim), hedef, varsayim)):
            puan[r["id"]] = float(p)
    return puan


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _girdi(metin_dizisi, ag_logit):
    t = _logit(metin_dizisi)
    a = np.full_like(t, ag_logit)
    return np.column_stack([t, a, t * a])


def birlestirici_egit(kayitlar, metin_puanlari, ag_puanlari):
    """Kesit satırları taban modeldeki 'onek2' kuralıyla: dolandırıcılıkta iki
    farklı sinyal türü görüldükten sonraki kesitler, normal aramalarda hepsi."""
    X, y = [], []
    for r, p in zip(kayitlar, metin_puanlari):
        n = len(r["konusma"])
        bas = (ortak.ilk_sinyal_turu(r, en_az=2) or n) if r["etiket"] == 1 else 1
        X.append(_girdi(p[bas - 1 :], ag_puanlari[r["id"]]))
        y += [r["etiket"]] * (n - bas + 1)
    m = make_pipeline(StandardScaler(), LogisticRegression(alpha=1.0, max_iter=2000))
    m.fit(np.vstack(X), y)
    return m


def birlesik_akis(m, kayitlar, metin_puanlari, ag_puanlari):
    return [m.decision_function(_girdi(p, ag_puanlari[r["id"]])) for r, p in zip(kayitlar, metin_puanlari)]


def ag_akis(kayitlar, ag_puanlari):
    return [np.full(len(r["konusma"]), ag_puanlari[r["id"]]) for r in kayitlar]


def degerlendirme(kayitlar, n_jobs):
    kat = ortak.katlar(kayitlar)
    sistemler = ["metin"] + [f"{s}_{v}" for v in VARSAYIMLAR for s in ("ag", "birlesik")]
    toplanan = {s: ([], [], []) for s in sistemler}  # kayıt, puan dizisi, eşik

    def ekle(sistem, kayit, puan, esik):
        toplanan[sistem][0].extend(kayit)
        toplanan[sistem][1].extend(puan)
        toplanan[sistem][2].extend([esik] * len(kayit))

    for f in range(ortak.KAT_SAYISI):
        t0 = time.time()
        test_k = [r for r in kayitlar if kat[r["tohum_id"]] == f]
        disi = [r for r in kayitlar if kat[r["tohum_id"]] != f]

        _, ayar, esik_metin, k_oof, p_oof = taban.ic_secim(disi, kat, taban.AYARLAR_IC, n_jobs)
        metin_m = taban.egit(disi, ayar)
        p_test = ortak.akis_puanlari(test_k, taban.puanlayici(metin_m, ayar[1]), ayar[1])
        ekle("metin", test_k, p_test, esik_metin)
        satir = f"  kat {f}: metin {taban.ayar_ad(ayar)}"

        for v in VARSAYIMLAR:
            a_oof = ag_kat_disi(disi, kat, v)
            ag_m = ag_egit(disi, v)
            a_test = dict(zip([r["id"] for r in test_k], map(float, ag_puan(ag_m, test_k, v))))

            esik_ag = ortak.esik_sec(k_oof, ag_akis(k_oof, a_oof))
            ekle(f"ag_{v}", test_k, ag_akis(test_k, a_test), esik_ag)

            b = birlestirici_egit(k_oof, p_oof, a_oof)
            esik_b = ortak.esik_sec(k_oof, birlesik_akis(b, k_oof, p_oof, a_oof))
            p_b = birlesik_akis(b, test_k, p_test, a_test)
            ekle(f"birlesik_{v}", test_k, p_b, esik_b)
            d = ortak.degerlendir(test_k, p_b, esik_b)["akis"]
            satir += (
                f" | birleşik-{v}: yakalama %{100 * d['yakalama']['oran']:.1f}"
                f" YA-zor %{100 * d['yanlis_alarm_zor_normal']['oran']:.1f}"
            )
        print(satir + f"  ({time.time() - t0:.0f} sn)", flush=True)

    return {s: ortak.degerlendir(*toplanan[s]) for s in sistemler}


DEMO_KATI = 0


def demo_sistemi(kayitlar, n_jobs, varsayim="temel"):
    """Demoda kullanılacak sistem. Kat 0 (48 tohum) eğitimin dışında tutulur
    ve demoda yalnızca bu aramalar oynatılır: model, gösterilen hiçbir aramayı
    eğitimde görmemiştir. Kurulum, değerlendirmedeki 1. dış katla aynıdır:
    kalan 5 katta iç çapraz doğrulama (eşik, birleştirici), modeller bu 5
    katın tamamıyla eğitilir."""
    kat = ortak.katlar(kayitlar)
    egitim = [r for r in kayitlar if kat[r["tohum_id"]] != DEMO_KATI]
    demo = [r for r in kayitlar if kat[r["tohum_id"]] == DEMO_KATI]
    _, ayar, esik_metin, k_oof, p_oof = taban.ic_secim(egitim, kat, taban.AYARLAR_IC, n_jobs)
    a_oof = ag_kat_disi(egitim, kat, varsayim)
    b = birlestirici_egit(k_oof, p_oof, a_oof)
    esik = ortak.esik_sec(k_oof, birlesik_akis(b, k_oof, p_oof, a_oof))
    paket = {
        "demo_kimlikleri": [r["id"] for r in demo],
        "metin_modeli": taban.egit(egitim, ayar),
        "metin_bicimi": ayar[1],
        "metin_ayari": taban.ayar_ad(ayar),
        "metin_esigi": esik_metin,
        "ag_modeli": ag_egit(egitim, varsayim),
        "ag_varsayimi": varsayim,
        "birlestirici": b,
        "esik": esik,
    }
    ortak.MODELLER.mkdir(exist_ok=True)
    joblib.dump(paket, ortak.MODELLER / "birlesik.joblib")
    return paket


def tablo(sonuc):
    adlar = {
        "metin": "Yalnız konuşma",
        "ag_temel": "Yalnız ağ verisi (temel)",
        "birlesik_temel": "Birleşik (temel)",
        "ag_kotumser": "Yalnız ağ verisi (kötümser)",
        "birlesik_kotumser": "Birleşik (kötümser)",
    }

    def y(o):
        return f"%{100 * o['oran']:5.1f} [{100 * o['guven_95'][0]:4.1f}-{100 * o['guven_95'][1]:4.1f}]"

    print(f"\n{'Sistem':30} {'Yakalama':>20} {'Talepten önce':>20} {'YA zor normal':>20} {'YA sıradan':>8} {'Medyan':>7}")
    for s, d in sonuc.items():
        a = d["akis"]
        print(
            f"{adlar[s]:30} {y(a['yakalama']):>20} {y(a['talepten_once_veya_aninda']):>20} "
            f"{y(a['yanlis_alarm_zor_normal']):>20} %{100 * a['yanlis_alarm_normal']['oran']:6.1f} "
            f"{a['medyan_alarm_sn'] or 0:5.0f} sn"
        )
    print("\nZor normal türüne göre yanlış alarm:")
    for s, d in sonuc.items():
        print(f"  {adlar[s]:28}", {k: round(v, 3) for k, v in d["kirilim"]["zor_normal_tur_yanlis_alarm"].items()})
    print("\n'Yakını kaza geçirdi' yakalama:", {adlar[s]: d["kirilim"]["dolandiricilik_senaryo_yakalama"]["yakin_kaza"] for s, d in sonuc.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--is-parcacigi", type=int, default=6)
    ap.add_argument("--yalniz-demo", action="store_true", help="değerlendirmeyi atla, yalnızca demo paketini kur")
    args = ap.parse_args()
    kayitlar = ortak.yukle()
    if args.yalniz_demo:
        paket = demo_sistemi(kayitlar, args.is_parcacigi)
        print(f"Demo sistemi: models/birlesik.joblib (metin {paket['metin_ayari']}, eşik {paket['esik']:.3f})")
        return
    print(f"{len(kayitlar)} konuşma; konuşma + ağ verisi, 6 katlı iç içe gruplu çapraz doğrulama")
    sonuc = degerlendirme(kayitlar, args.is_parcacigi)
    tablo(sonuc)
    yol = ortak.SONUC / "birlesik.json"
    yol.write_text(
        json.dumps(
            {"yontem": "6 katlı iç içe gruplu çapraz doğrulama; birleştirici ve eşikler kat dışı puanlardan", "sistemler": sonuc},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSonuçlar: {yol.relative_to(ortak.KOK)}")
    paket = demo_sistemi(kayitlar, args.is_parcacigi)
    print(f"Demo sistemi: models/birlesik.joblib (metin {paket['metin_ayari']}, eşik {paket['esik']:.3f})")


if __name__ == "__main__":
    main()
