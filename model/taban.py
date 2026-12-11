"""Taban model: TF-IDF (kelime + harf n-gram) ve lojistik regresyon.

Kullanım (depo kökünden):
    .venv/bin/python -m model.taban                      # iç içe çapraz doğrulama (varsayılan)
    .venv/bin/python -m model.taban --esik dogrulama     # eski yöntem: tek doğrulama katı
    .venv/bin/python -m model.taban --senaryo-disi       # hiç görülmemiş dolandırıcılık türü

Dış döngü: 6 kat; her test katı yalnızca bir kez, en sonda puanlanır. Altı test
katının tahminleri birleşince 288 tohumun her biri tam bir kez test edilmiş olur.

Eşik, zor normal aramalarda yanlış alarm %3'ü geçmeyecek şekilde seçilir.
  --esik ic (varsayılan): test dışındaki 5 kat üzerinde iç çapraz doğrulama;
      her iç kat kalan 4 katla eğitilen modelle puanlanır, ayar ve eşik bu
      kat dışı puanlardan seçilir (80 zor normal tohum). Son model 5 katın
      tamamıyla eğitilir.
  --esik dogrulama: 4 kat eğitim, 1 kat doğrulama (16 zor normal tohum).
"""

import argparse
import collections
import itertools
import json
import time

import joblib
import numpy as np
from joblib import Parallel, delayed
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from model import ortak

AYARLAR = list(itertools.product(["tam", "onek", "onek2"], ["birlesik", "ayri", "A"], [1.0, 8.0]))
# İç çapraz doğrulamada yalnızca 'onek2' denenir: eski yöntemde 6 katın 5'inde
# seçilen kural buydu, ve her ayar için 5 model eğitmek gerekir.
AYARLAR_IC = list(itertools.product(["onek2"], ["birlesik", "ayri", "A"], [1.0, 8.0]))


def _vektorlestirici():
    return FeatureUnion(
        [
            ("kelime", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
            (
                "harf",
                TfidfVectorizer(
                    analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True, max_features=200_000
                ),
            ),
        ]
    )


def model_kur(bicim, C):
    if bicim == "ayri":
        ozellik = ColumnTransformer([("arayan", _vektorlestirici(), 0), ("aranan", _vektorlestirici(), 1)])
    else:
        ozellik = _vektorlestirici()
    return Pipeline([("ozellik", ozellik), ("sinif", LogisticRegression(alpha=1.0 / C, max_iter=3000))])


def _girdi(metinler, bicim):
    if bicim == "ayri":
        dizi = np.empty((len(metinler), 2), dtype=object)
        dizi[:] = metinler
        return dizi
    return list(metinler)


def egitim_ornekleri(kayitlar, egitim, bicim):
    """egitim='tam': her konuşma bir kez, tamamıyla.
    egitim='onek': her konuşmanın tur tur kesilmiş halleri. Dolandırıcılıkta
    ilk sinyalden önceki kesitler (henüz ayırt edilemeyen selamlaşma)
    kullanılmaz; normal aramaların tüm kesitleri 0 etiketlidir.
    egitim='onek2': aynı, ama dolandırıcılık kesitleri en az iki farklı sinyal
    türü görüldükten sonra başlar. Yalnızca "bankadan arıyorum" gibi tek bir
    otorite cümlesi gerçek aramalarda da geçtiği için belirsizdir; bu
    kesitler eğitimde hiç kullanılmaz."""
    X, y = [], []
    for r in kayitlar:
        n = len(r["konusma"])
        if egitim == "tam":
            X.append(ortak.onek_metni(r, n, bicim))
            y.append(r["etiket"])
            continue
        if r["etiket"] == 1:
            bas = ortak.ilk_sinyal_turu(r, en_az=2 if egitim == "onek2" else 1) or n
        else:
            bas = 1
        for k in range(bas or 1, n + 1):
            X.append(ortak.onek_metni(r, k, bicim))
            y.append(r["etiket"])
    return X, y


def egit(kayitlar, ayar):
    egitim, bicim, C = ayar
    X, y = egitim_ornekleri(kayitlar, egitim, bicim)
    m = model_kur(bicim, C)
    m.fit(_girdi(X, bicim), y)
    return m


def puanlayici(m, bicim):
    return lambda metinler: m.predict_proba(_girdi(metinler, bicim))[:, 1]


def dogrulamada_olc(m, ayar, dogrulama_k):
    p = ortak.akis_puanlari(dogrulama_k, puanlayici(m, ayar[1]), ayar[1])
    esik = ortak.esik_sec(dogrulama_k, p)
    d = ortak.degerlendir(dogrulama_k, p, esik)
    a = d["akis"]
    # Birincil ölçüt: para/kod istenmeden önce uyarabilmek; eşitlikte genel yakalama.
    anahtar = (a["talepten_once_veya_aninda"]["oran"], a["yakalama"]["oran"], d["konusma_sonu"]["roc_auc"])
    return anahtar, esik


def ayar_ad(ayar):
    return f"{ayar[0]}/{ayar[1]}/C={ayar[2]:g}"


def capraz_dogrulama(kayitlar):
    test_hepsi, puan_hepsi, esik_hepsi, katlar = [], [], [], []
    for f in range(ortak.KAT_SAYISI):
        t0 = time.time()
        egitim_k, dogrulama_k, test_k = ortak.kat_ayir(kayitlar, f)
        denemeler = []
        for ayar in AYARLAR:
            m = egit(egitim_k, ayar)
            anahtar, esik = dogrulamada_olc(m, ayar, dogrulama_k)
            denemeler.append((anahtar, ayar, m, esik))
        anahtar, ayar, m, esik = max(denemeler, key=lambda x: x[0])
        p_test = ortak.akis_puanlari(test_k, puanlayici(m, ayar[1]), ayar[1])
        d = ortak.degerlendir(test_k, p_test, esik)
        test_hepsi += test_k
        puan_hepsi += p_test
        esik_hepsi += [esik] * len(test_k)
        katlar.append(
            {
                "kat": f,
                "ayar": ayar_ad(ayar),
                "esik": esik,
                "dogrulama_talepten_once": anahtar[0],
                "test_yakalama": d["akis"]["yakalama"]["oran"],
                "test_talepten_once": d["akis"]["talepten_once_veya_aninda"]["oran"],
                "test_yanlis_alarm_zor": d["akis"]["yanlis_alarm_zor_normal"]["oran"],
            }
        )
        k = katlar[-1]
        print(
            f"  kat {f}: {k['ayar']:20} eşik {esik:.3f} | test: yakalama %{100 * k['test_yakalama']:5.1f}  "
            f"talepten önce %{100 * k['test_talepten_once']:5.1f}  YA-zor %{100 * k['test_yanlis_alarm_zor']:4.1f}"
            f"  ({time.time() - t0:.0f} sn)",
            flush=True,
        )
    havuz = ortak.degerlendir(test_hepsi, puan_hepsi, esik_hepsi)
    return havuz, katlar


def _kat_puanla(egitim_k, puanlanacak, ayar):
    m = egit(egitim_k, ayar)
    return ortak.akis_puanlari(puanlanacak, puanlayici(m, ayar[1]), ayar[1])


def ic_secim(kayitlar, kat, ayarlar, n_jobs):
    """İç çapraz doğrulama: kayıtların her katı, kalan katlarla eğitilen
    modelle puanlanır; ayar ve eşik bu kat dışı puanlardan seçilir.
    Döner: (ölçüt, ayar, eşik, kat dışı kayıtlar, kat dışı puan dizileri)."""
    ic_katlar = sorted({kat[r["tohum_id"]] for r in kayitlar})
    bol = {
        j: ([r for r in kayitlar if kat[r["tohum_id"]] != j], [r for r in kayitlar if kat[r["tohum_id"]] == j])
        for j in ic_katlar
    }
    isler = [(ayar, j) for ayar in ayarlar for j in ic_katlar]
    sonuc = Parallel(n_jobs=n_jobs)(delayed(_kat_puanla)(bol[j][0], bol[j][1], ayar) for ayar, j in isler)
    en_iyi = None
    for ayar in ayarlar:
        k, p = [], []
        for (a, j), s in zip(isler, sonuc):
            if a == ayar:
                k += bol[j][1]
                p += s
        esik = ortak.esik_sec(k, p)
        d = ortak.degerlendir(k, p, esik)
        a = d["akis"]
        anahtar = (a["talepten_once_veya_aninda"]["oran"], a["yakalama"]["oran"], d["konusma_sonu"]["roc_auc"])
        if en_iyi is None or anahtar > en_iyi[0]:
            en_iyi = (anahtar, ayar, esik, k, p)
    return en_iyi


def capraz_dogrulama_ic(kayitlar, n_jobs):
    kat = ortak.katlar(kayitlar)
    test_hepsi, puan_hepsi, esik_hepsi, katlar = [], [], [], []
    for f in range(ortak.KAT_SAYISI):
        t0 = time.time()
        test_k = [r for r in kayitlar if kat[r["tohum_id"]] == f]
        disi = [r for r in kayitlar if kat[r["tohum_id"]] != f]
        anahtar, ayar, esik, _, _ = ic_secim(disi, kat, AYARLAR_IC, n_jobs)
        m = egit(disi, ayar)
        p_test = ortak.akis_puanlari(test_k, puanlayici(m, ayar[1]), ayar[1])
        d = ortak.degerlendir(test_k, p_test, esik)
        test_hepsi += test_k
        puan_hepsi += p_test
        esik_hepsi += [esik] * len(test_k)
        katlar.append(
            {
                "kat": f,
                "ayar": ayar_ad(ayar),
                "esik": esik,
                "ic_talepten_once": anahtar[0],
                "test_yakalama": d["akis"]["yakalama"]["oran"],
                "test_talepten_once": d["akis"]["talepten_once_veya_aninda"]["oran"],
                "test_yanlis_alarm_zor": d["akis"]["yanlis_alarm_zor_normal"]["oran"],
            }
        )
        k = katlar[-1]
        print(
            f"  kat {f}: {k['ayar']:20} eşik {esik:.3f} | test: yakalama %{100 * k['test_yakalama']:5.1f}  "
            f"talepten önce %{100 * k['test_talepten_once']:5.1f}  YA-zor %{100 * k['test_yanlis_alarm_zor']:4.1f}"
            f"  ({time.time() - t0:.0f} sn)",
            flush=True,
        )
    return ortak.degerlendir(test_hepsi, puan_hepsi, esik_hepsi), katlar


def demo_modeli_ic(kayitlar, n_jobs):
    """Demo modeli: ayar ve eşik 6 katın tamamında iç çapraz doğrulamayla
    (96 zor normal tohum) seçilir, model 288 tohumun hepsiyle eğitilir."""
    kat = ortak.katlar(kayitlar)
    _, ayar, esik, _, _ = ic_secim(kayitlar, kat, AYARLAR_IC, n_jobs)
    m = egit(kayitlar, ayar)
    ortak.MODELLER.mkdir(exist_ok=True)
    joblib.dump({"model": m, "bicim": ayar[1], "esik": esik, "ayar": ayar_ad(ayar)}, ortak.MODELLER / "taban.joblib")
    return ayar, esik


def demo_modeli(kayitlar, ayar):
    """Demoda kullanılacak tek model: kat 0 doğrulama (eşik), kalan beş kat eğitim."""
    kat = ortak.katlar(kayitlar)
    egitim_k = [r for r in kayitlar if kat[r["tohum_id"]] != 0]
    dogrulama_k = [r for r in kayitlar if kat[r["tohum_id"]] == 0]
    m = egit(egitim_k, ayar)
    _, esik = dogrulamada_olc(m, ayar, dogrulama_k)
    ortak.MODELLER.mkdir(exist_ok=True)
    joblib.dump({"model": m, "bicim": ayar[1], "esik": esik, "ayar": ayar_ad(ayar)}, ortak.MODELLER / "taban.joblib")
    return esik


def senaryo_disi(kayitlar, ayar):
    """Her dolandırıcılık türü eğitimden tamamen çıkarılır; model o türü hiç
    görmeden yakalayabiliyor mu? Eşik kat 0'da (o tür hariç) seçilir."""
    kat = ortak.katlar(kayitlar)
    sonuc = {}
    for s in sorted({r["senaryo"] for r in kayitlar if r["etiket"] == 1}):
        egitim_k = [r for r in kayitlar if kat[r["tohum_id"]] != 0 and r["senaryo"] != s]
        dogrulama_k = [r for r in kayitlar if kat[r["tohum_id"]] == 0 and r["senaryo"] != s]
        m = egit(egitim_k, ayar)
        _, esik = dogrulamada_olc(m, ayar, dogrulama_k)
        gorulmemis = [r for r in kayitlar if r["senaryo"] == s]  # 12 tohumun hepsi
        d = ortak.degerlendir(gorulmemis, ortak.akis_puanlari(gorulmemis, puanlayici(m, ayar[1]), ayar[1]), esik)
        sonuc[s] = {
            "yakalama": d["akis"]["yakalama"]["oran"],
            "talepten_once": d["akis"]["talepten_once_veya_aninda"]["oran"],
        }
        print(
            f"  {s:20} yakalama %{100 * sonuc[s]['yakalama']:5.1f}  talepten önce %{100 * sonuc[s]['talepten_once']:5.1f}",
            flush=True,
        )
    ort = {k: float(np.mean([v[k] for v in sonuc.values()])) for k in ("yakalama", "talepten_once")}
    print(f"  {'ORTALAMA':20} yakalama %{100 * ort['yakalama']:5.1f}  talepten önce %{100 * ort['talepten_once']:5.1f}")
    return {"ayar": ayar_ad(ayar), "senaryo": sonuc, "ortalama": ort}


def _ayar_coz(ad):
    egitim, bicim, c = ad.split("/")
    return (egitim, bicim, float(c.removeprefix("C=")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--senaryo-disi", action="store_true", help="görülmemiş dolandırıcılık türü testi")
    ap.add_argument("--esik", default="ic", choices=["ic", "dogrulama"], help="eşik ve ayar seçim yöntemi")
    ap.add_argument("--is-parcacigi", type=int, default=6, help="paralel eğitilen model sayısı")
    args = ap.parse_args()
    kayitlar = ortak.yukle()
    ortak.SONUC.mkdir(exist_ok=True)
    yol = ortak.SONUC / ("taban.json" if args.esik == "ic" else "taban_dogrulama_esigi.json")

    if args.senaryo_disi:
        sonuc = json.loads(yol.read_text(encoding="utf-8"))
        print("Görülmemiş dolandırıcılık türü testi:")
        sonuc["senaryo_disi"] = senaryo_disi(kayitlar, _ayar_coz(sonuc["demo_ayari"]))
    elif args.esik == "ic":
        print(
            f"{len(kayitlar)} konuşma, {ortak.KAT_SAYISI} katlı iç içe gruplu çapraz doğrulama, "
            f"{len(AYARLAR_IC)} ayar, eşik iç çapraz doğrulamadan"
        )
        havuz, katlar = capraz_dogrulama_ic(kayitlar, args.is_parcacigi)
        ortak.ozet_yaz("İÇ İÇE ÇAPRAZ DOĞRULAMA, 6 test katı birleşik", havuz)
        k = havuz["kirilim"]
        print("\nSenaryoya göre yakalama:", k["dolandiricilik_senaryo_yakalama"])
        print("Zorluğa göre yakalama:", k["dolandiricilik_zorluk_yakalama"])
        print("Zor normal türüne göre yanlış alarm:", k["zor_normal_tur_yanlis_alarm"])
        print("Ses benzeri metinde yakalama:", k["asr_benzeri_yakalama"])
        ayar, esik = demo_modeli_ic(kayitlar, args.is_parcacigi)
        print(f"\nDemo modeli: {ayar_ad(ayar)}, eşik {esik:.3f} -> models/taban.joblib")
        sonuc = {
            "yontem": "6 katlı iç içe gruplu çapraz doğrulama; ayar ve eşik iç çapraz doğrulamadan",
            "katlar": katlar,
            "havuz": havuz,
            "demo_ayari": ayar_ad(ayar),
            "demo_esik": esik,
        }
    else:
        print(f"{len(kayitlar)} konuşma, {ortak.KAT_SAYISI} katlı gruplu çapraz doğrulama, {len(AYARLAR)} ayar")
        havuz, katlar = capraz_dogrulama(kayitlar)
        ortak.ozet_yaz("ÇAPRAZ DOĞRULAMA, 6 test katı birleşik", havuz)
        k = havuz["kirilim"]
        print("\nSenaryoya göre yakalama:", k["dolandiricilik_senaryo_yakalama"])
        print("Zorluğa göre yakalama:", k["dolandiricilik_zorluk_yakalama"])
        print("Zor normal türüne göre yanlış alarm:", k["zor_normal_tur_yanlis_alarm"])
        print("Ses benzeri metinde yakalama:", k["asr_benzeri_yakalama"])
        en_sik = collections.Counter(x["ayar"] for x in katlar).most_common(1)[0][0]
        esik = demo_modeli(kayitlar, _ayar_coz(en_sik))
        print(f"\nDemo modeli: {en_sik}, eşik {esik:.3f} -> models/taban.joblib")
        sonuc = {"yontem": "6 katlı gruplu çapraz doğrulama", "katlar": katlar, "havuz": havuz, "demo_ayari": en_sik}
    yol.write_text(json.dumps(sonuc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Sonuçlar: {yol.relative_to(ortak.KOK)}")


if __name__ == "__main__":
    main()
