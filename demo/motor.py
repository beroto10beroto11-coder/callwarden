"""Demo puanlama motoru: bir aramayı tur tur puanlar.

Kayıtlı birleşik sistemi (models/birlesik.joblib) kullanır. Paket yoksa:
    .venv/bin/python -m model.birlesik --yalniz-demo
"""

import json
from functools import lru_cache

import joblib
import numpy as np
from sklearn.pipeline import FeatureUnion

from model import birlesik, ortak
from veri import ag, senaryolar

# Ekranda gösterilen risk 0-100 arası; alarm eşiği 70'e denk gelir.
GOSTERIM_ESIGI = 70
_KAYMA = float(np.log(GOSTERIM_ESIGI / (100 - GOSTERIM_ESIGI)))


@lru_cache(maxsize=1)
def paket():
    yol = ortak.MODELLER / "birlesik.joblib"
    if not yol.exists():
        raise FileNotFoundError(
            "models/birlesik.joblib yok. Önce: .venv/bin/python -m model.birlesik --yalniz-demo"
        )
    return joblib.load(yol)


@lru_cache(maxsize=1)
def kayitlar():
    return {r["id"]: r for r in ortak.yukle()}


def senaryo_adi(senaryo):
    if senaryo in senaryolar.DOLANDIRICILIK:
        return senaryolar.DOLANDIRICILIK[senaryo]["ad"]
    return {**senaryolar.ZOR_NORMAL, **senaryolar.NORMAL}.get(senaryo, senaryo)


def _risk(puan, esik):
    """Birleşik puanı 0-100 riske çevirir; eşik 70'e denk gelir."""
    return float(100 / (1 + np.exp(-(puan - esik + _KAYMA))))


# Yalnızca ekrandaki açıklama listesinden ayıklanır; modeli etkilemez.
_GOSTERME = {"ve", "bir", "bu", "şu", "o", "size", "sizin", "siz", "ben", "için", "da", "de", "mi", "mı", "ki", "ile", "çok"}


def _gosterilir(ifade):
    parcalar = ifade.split()
    return not all(p.isdigit() or len(p) <= 2 or p in _GOSTERME for p in parcalar)


def _onemli_ifadeler(metin, adet=5):
    """Lojistik regresyonda kelime özelliklerinin bu metindeki katkısı:
    dolandırıcılık yönünde en çok iten ifadeler. Yalnızca sayı veya bağlaç
    gibi anlamsız parçalardan oluşan ifadeler gösterilmez."""
    p = paket()["metin_modeli"]
    ozellik, sinif = p.named_steps["ozellik"], p.named_steps["sinif"]
    if not isinstance(ozellik, FeatureUnion):
        return []
    kelime = dict(ozellik.transformer_list)["kelime"]
    adlar = kelime.get_feature_names_out()
    agirlik = sinif.coef_[0][: len(adlar)]
    x = kelime.transform([metin]).tocoo()
    katki = sorted(
        ((float(v * agirlik[j]), adlar[j]) for j, v in zip(x.col, x.data) if v * agirlik[j] > 0 and _gosterilir(adlar[j])),
        reverse=True,
    )
    return [{"ifade": a, "katki": round(k, 3)} for k, a in katki[:adet]]


def puanla(konusma, ag_verisi, kimlik="serbest"):
    """konusma: [{"k": "A"|"B", "m": str}, ...]; ag_verisi: veri.ag.ag_verisi biçiminde."""
    pk = paket()
    kayit = {"id": kimlik, "konusma": konusma}
    bicim = pk["metin_bicimi"]
    metinler = [ortak.onek_metni(kayit, k, bicim) for k in range(1, len(konusma) + 1)]
    metin_olasilik = pk["metin_modeli"].predict_proba(metinler)[:, 1]
    ag_logit = float(pk["ag_modeli"].predict(np.array([ag.ozellik_vektoru(ag_verisi)]), raw_score=True)[0])
    birlesik_puan = birlesik.birlesik_akis(pk["birlestirici"], [kayit], [metin_olasilik], {kimlik: ag_logit})[0]

    turlar, alarm = [], None
    for i, (t, mo, bp) in enumerate(zip(konusma, metin_olasilik, birlesik_puan), start=1):
        risk = _risk(bp, pk["esik"])
        if alarm is None and bp >= pk["esik"]:
            alarm = i
        turlar.append(
            {
                "tur": i,
                "k": t["k"],
                "m": t["m"],
                "sure_sn": round(ortak.sure_sn(kayit, i), 1),
                "metin_riski": round(100 * float(mo), 1),
                "risk": round(risk, 1),
                "onemli_ifadeler": _onemli_ifadeler(metinler[i - 1]) if t["k"] == "A" or bicim != "A" else [],
            }
        )
    return {
        "ag": ag_verisi,
        "ag_riski": round(100 / (1 + np.exp(-ag_logit)), 1),
        "turlar": turlar,
        "alarm_turu": alarm,
        "gosterim_esigi": GOSTERIM_ESIGI,
    }


def arama_listesi():
    """Demoda oynatılabilecek aramalar: eğitimde hiç görülmemiş kat 0.
    Her tohumdan düz yazılı ilk kopya (v00) alınır."""
    k = kayitlar()
    liste = []
    for i in paket()["demo_kimlikleri"]:
        r = k[i]
        if r["asr_benzeri"] or not i.endswith("-v00"):
            continue
        liste.append(
            {
                "id": i,
                "grup": r["grup"],
                "senaryo": r["senaryo"],
                "senaryo_adi": senaryo_adi(r["senaryo"]),
                "zorluk": r["zorluk"],
            }
        )
    sira = {"dolandiricilik": 0, "zor_normal": 1, "normal": 2}
    return sorted(liste, key=lambda x: (sira[x["grup"]], x["senaryo_adi"], x["id"]))


def arama(kimlik):
    r = kayitlar()[kimlik]
    if kimlik not in set(paket()["demo_kimlikleri"]):
        raise KeyError("Bu arama eğitimde kullanıldı; demoda yalnızca görülmemiş aramalar oynatılır.")
    sonuc = puanla([{"k": t["k"], "m": t["m"]} for t in r["konusma"]], ag.ag_verisi(r, "temel"), kimlik)
    sonuc.update(
        {
            "id": kimlik,
            "grup": r["grup"],
            "etiket": r["etiket"],
            "senaryo_adi": senaryo_adi(r["senaryo"]),
            "zorluk": r["zorluk"],
            "ilk_talep_turu": ortak.ilk_talep_turu(r) if r["etiket"] == 1 else None,
            "sinyaller": [t.get("s") or [] for t in r["konusma"]],
        }
    )
    return sonuc


@lru_cache(maxsize=1)
def basarim():
    """6 katlı değerlendirmenin özeti (sonuclar/birlesik.json)."""
    d = json.loads((ortak.SONUC / "birlesik.json").read_text(encoding="utf-8"))["sistemler"]

    def oz(s):
        a = d[s]["akis"]
        return {
            "yakalama": a["yakalama"]["oran"],
            "talepten_once": a["talepten_once_veya_aninda"]["oran"],
            "ilk_60_sn": a["ilk_60_sn_icinde"]["oran"],
            "yanlis_alarm_zor": a["yanlis_alarm_zor_normal"]["oran"],
            "yanlis_alarm_normal": a["yanlis_alarm_normal"]["oran"],
            "medyan_sn": a["medyan_alarm_sn"],
        }

    return {s: oz(s) for s in d}
