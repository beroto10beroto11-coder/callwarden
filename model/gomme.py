"""Donmuş Türkçe dil modeli + lojistik regresyon.

Dil modelinin ağırlıkları değişmez: her konuşma kesitinin anlam vektörü
(son katmanın ortalaması) bir kez çıkarılır, üzerine lojistik regresyon
kurulur. Az veriyle ince ayar yapılan modelin ezberleme sorunu burada yoktur.

Kullanım (depo kökünden):
    .venv/bin/python -m model.gomme --bicim A

Değerlendirme taban modelle aynıdır: 6 katlı gruplu çapraz doğrulama,
ayar ve eşik doğrulama katında, test katı yalnızca puanlanır.
"""

import argparse
import json
import time

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoTokenizer

from model import ortak

C_DEGERLERI = [0.01, 0.1, 1.0]


@torch.no_grad()
def gommeleri_cikar(kayitlar, bicim, model_adi, max_uzunluk=512, batch=64):
    """Her (konuşma, k) kesiti için ortalama havuzlanmış son katman vektörü."""
    yol = ortak.MODELLER / f"gomme_{bicim}.npz"
    if yol.exists():
        d = np.load(yol, allow_pickle=False)
        return d["vektor"], {(i, int(k)): n for n, (i, k) in enumerate(zip(d["kimlik"], d["k"]))}
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_adi, strip_accents=False)
    tok.truncation_side = "left"
    model = AutoModel.from_pretrained(model_adi).to(cihaz).eval()

    anahtar, metin = [], []
    for r in kayitlar:
        for k in range(1, len(r["konusma"]) + 1):
            anahtar.append((r["id"], k))
            metin.append(ortak.onek_metni(r, k, bicim))
    sira = np.argsort([len(m) for m in metin])
    vektor = np.empty((len(metin), model.config.hidden_size), dtype=np.float32)
    t0 = time.time()
    for i in range(0, len(sira), batch):
        idx = sira[i : i + batch]
        girdi = tok(
            [metin[j] for j in idx], truncation=True, max_length=max_uzunluk, padding=True, return_tensors="pt"
        ).to(cihaz)
        gizli = model(**girdi).last_hidden_state.float()
        maske = girdi["attention_mask"].unsqueeze(-1).float()
        vektor[idx] = ((gizli * maske).sum(1) / maske.sum(1)).cpu().numpy()
    print(f"{len(metin)} kesitin vektörü çıkarıldı ({time.time() - t0:.0f} sn)", flush=True)
    ortak.MODELLER.mkdir(exist_ok=True)
    np.savez(
        yol,
        vektor=vektor,
        kimlik=np.array([a[0] for a in anahtar]),
        k=np.array([a[1] for a in anahtar]),
    )
    return vektor, {a: n for n, a in enumerate(anahtar)}


def egitim_satirlari(kayitlar, indeks):
    """Taban modeldeki 'onek2' kuralı: dolandırıcılık kesitleri iki farklı
    sinyal türü görüldükten sonra başlar."""
    satir, y = [], []
    for r in kayitlar:
        n = len(r["konusma"])
        bas = (ortak.ilk_sinyal_turu(r, en_az=2) or n) if r["etiket"] == 1 else 1
        for k in range(bas, n + 1):
            satir.append(indeks[(r["id"], k)])
            y.append(r["etiket"])
    return np.array(satir), np.array(y)


def akis(kayitlar, vektor, indeks, sinif):
    return [
        sinif.decision_function(vektor[[indeks[(r["id"], k)] for k in range(1, len(r["konusma"]) + 1)]])
        for r in kayitlar
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="dbmdz/bert-base-turkish-128k-uncased")
    ap.add_argument("--bicim", default="A", choices=["A", "etiketli", "birlesik"])
    args = ap.parse_args()

    kayitlar = ortak.yukle()
    vektor, indeks = gommeleri_cikar(kayitlar, args.bicim, args.model)

    test_hepsi, puan_hepsi, esik_hepsi, katlar = [], [], [], []
    for f in range(ortak.KAT_SAYISI):
        egitim_k, dogrulama_k, test_k = ortak.kat_ayir(kayitlar, f)
        X_idx, y = egitim_satirlari(egitim_k, indeks)
        en_iyi = None
        for C in C_DEGERLERI:
            sinif = make_pipeline(StandardScaler(), LogisticRegression(alpha=1.0 / C, max_iter=5000))
            sinif.fit(vektor[X_idx], y)
            p = akis(dogrulama_k, vektor, indeks, sinif)
            esik = ortak.esik_sec(dogrulama_k, p)
            a = ortak.degerlendir(dogrulama_k, p, esik)["akis"]
            anahtar = (a["talepten_once_veya_aninda"]["oran"], a["yakalama"]["oran"])
            if en_iyi is None or anahtar > en_iyi[0]:
                en_iyi = (anahtar, C, sinif, esik)
        _, C, sinif, esik = en_iyi
        p_test = akis(test_k, vektor, indeks, sinif)
        d = ortak.degerlendir(test_k, p_test, esik)["akis"]
        test_hepsi += test_k
        puan_hepsi += p_test
        esik_hepsi += [esik] * len(test_k)
        katlar.append({"kat": f, "C": C, "esik": esik})
        print(
            f"  kat {f}: C={C:<5g} eşik {esik:7.3f} | test: yakalama %{100 * d['yakalama']['oran']:5.1f}  "
            f"talepten önce %{100 * d['talepten_once_veya_aninda']['oran']:5.1f}  "
            f"YA-zor %{100 * d['yanlis_alarm_zor_normal']['oran']:4.1f}",
            flush=True,
        )
    havuz = ortak.degerlendir(test_hepsi, puan_hepsi, esik_hepsi)
    ortak.ozet_yaz(f"Donmuş dil modeli + LR ({args.bicim}), 6 test katı birleşik", havuz)
    k = havuz["kirilim"]
    print("\nSenaryoya göre yakalama:", k["dolandiricilik_senaryo_yakalama"])
    print("Zor normal türüne göre yanlış alarm:", k["zor_normal_tur_yanlis_alarm"])
    yol = ortak.SONUC / f"gomme_{args.bicim}.json"
    yol.write_text(
        json.dumps({"yontem": "6 katlı gruplu çapraz doğrulama", "ayarlar": vars(args), "katlar": katlar, "havuz": havuz}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nSonuçlar: {yol.relative_to(ortak.KOK)}")


if __name__ == "__main__":
    main()
