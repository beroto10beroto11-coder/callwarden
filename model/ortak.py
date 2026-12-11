"""Modellerin ortak veri, metin ve akış (canlı arama) değerlendirme araçları.

Akış değerlendirmesi: konuşma tur tur ilerler; her turdan sonra o ana kadarki
metin puanlanır. Puan eşiği ilk aştığında alarm çalar. Bir arama için
alarm bir kez çaldı mı, o arama "alarm verildi" sayılır (canlı kullanımda
olduğu gibi). Böylece yanlış alarm oranı konuşma sonundaki tek bir puana
göre değil, konuşmanın herhangi bir anına göre hesaplanır; bu daha katıdır.
"""

import json
import math
import re
import unicodedata
from pathlib import Path

import numpy as np

KOK = Path(__file__).resolve().parent.parent
VERI = KOK / "veri" / "uretilen" / "diyaloglar.jsonl"
SONUC = KOK / "sonuclar"
MODELLER = KOK / "models"

# Tahmini süre için konuşma hızı (kelime/dakika). Türkçe kelimeler eklerle
# uzadığı için dakikada 130 kelime temkinli (süreyi uzun gösteren) bir değer.
KONUSMA_HIZI = 130
HEDEF_YANLIS_ALARM = 0.03  # zor normal aramalarda üst sınır


KAT_SAYISI = 6
BOOTSTRAP = 2000


def yukle(yol=VERI):
    with open(yol, encoding="utf-8") as f:
        return [json.loads(satir) for satir in f]


def ayir(kayitlar, ayrim):
    return [r for r in kayitlar if r["ayrim"] == ayrim]


def katlar(kayitlar, tohum=42):
    """Tohum diyalog -> kat numarası. Her senaryonun 12 tohumu 6 kata ikişer
    dağılır; bir tohumun bütün kopyaları aynı kattadır (sızıntı yok)."""
    rng = np.random.default_rng(tohum)
    senaryo_tohum = {}
    for r in kayitlar:
        senaryo_tohum.setdefault(r["senaryo"], set()).add(r["tohum_id"])
    kat = {}
    for s in sorted(senaryo_tohum):
        liste = sorted(senaryo_tohum[s])
        rng.shuffle(liste)
        for i, t in enumerate(liste):
            kat[t] = i % KAT_SAYISI
    return kat


def kat_ayir(kayitlar, test_kat):
    """Gruplu çapraz doğrulama: test katı, bir sonraki kat doğrulama
    (eşik ve ayar seçimi), kalan dört kat eğitim."""
    kat = katlar(kayitlar)
    dogrulama_kat = (test_kat + 1) % KAT_SAYISI
    egitim, dogrulama, test = [], [], []
    for r in kayitlar:
        k = kat[r["tohum_id"]]
        (test if k == test_kat else dogrulama if k == dogrulama_kat else egitim).append(r)
    return egitim, dogrulama, test


_NOKTALAMA = re.compile(r"[^\w\s]", re.UNICODE)
_BOSLUK = re.compile(r"\s+")


def normalize(metin):
    """Türkçe küçük harf, noktalama yok: yazıya çevrilmiş ses gibi."""
    metin = unicodedata.normalize("NFC", metin)
    metin = metin.replace("I", "ı").replace("İ", "i").lower()
    metin = _NOKTALAMA.sub(" ", metin)
    return _BOSLUK.sub(" ", metin).strip()


def turlar(kayit, konusmaci=None):
    """(konuşmacı, normalize metin) listesi."""
    return [
        (t["k"], normalize(t["m"]))
        for t in kayit["konusma"]
        if konusmaci is None or t["k"] == konusmaci
    ]


def onek_metni(kayit, k, bicim):
    """İlk k turun metni. bicim: 'birlesik' (tek metin), 'A' (yalnız arayan),
    'ayri' ((arayan, aranan) ikilisi), 'etiketli' (her tur konuşmacı adıyla)."""
    secili = kayit["konusma"][:k]
    if bicim == "etiketli":
        return " ".join(
            f"{'arayan' if t['k'] == 'A' else 'aranan'}: {normalize(t['m'])}" for t in secili
        )
    a = " ".join(normalize(t["m"]) for t in secili if t["k"] == "A")
    b = " ".join(normalize(t["m"]) for t in secili if t["k"] == "B")
    if bicim == "A":
        return a
    if bicim == "ayri":
        return (a, b)
    return " ".join(normalize(t["m"]) for t in secili)


def ilk_talep_turu(kayit):
    """Para/kod/bilgi talebinin ilk geçtiği tur (1'den sayılır); yoksa None."""
    for i, t in enumerate(kayit["konusma"], start=1):
        if "talep" in (t.get("s") or []):
            return i
    return None


def ilk_sinyal_turu(kayit, en_az=1):
    """O ana kadar en az `en_az` farklı sinyal türünün görüldüğü ilk tur."""
    gorulen = set()
    for i, t in enumerate(kayit["konusma"], start=1):
        gorulen.update(t.get("s") or [])
        if len(gorulen) >= en_az:
            return i
    return None


def sure_sn(kayit, k):
    """İlk k turun tahmini süresi (saniye)."""
    kelime = sum(len(t["m"].split()) for t in kayit["konusma"][:k])
    return kelime / (KONUSMA_HIZI / 60)


def akis_puanlari(kayitlar, puanla, bicim):
    """Her kayıt için tur tur puan dizisi. puanla: metin listesi -> olasılık."""
    girdiler, sinirlar = [], []
    for r in kayitlar:
        bas = len(girdiler)
        girdiler.extend(onek_metni(r, k, bicim) for k in range(1, len(r["konusma"]) + 1))
        sinirlar.append((bas, len(girdiler)))
    p = np.asarray(puanla(girdiler), dtype=float)
    return [p[b:s] for b, s in sinirlar]


def alarm_turu(puanlar, esik):
    """Eşiğin ilk aşıldığı tur (1'den), yoksa None."""
    idx = np.flatnonzero(puanlar >= esik)
    return int(idx[0]) + 1 if idx.size else None


def esik_sec(kayitlar, puan_dizileri, hedef=HEDEF_YANLIS_ALARM):
    """Zor normal aramalarda konuşmanın herhangi bir anında alarm oranı
    hedefi geçmeyecek en düşük eşik."""
    tepe = np.sort(
        [p.max() for r, p in zip(kayitlar, puan_dizileri) if r["grup"] == "zor_normal"]
    )[::-1]
    izin = int(math.floor(hedef * len(tepe)))
    return float(np.nextafter(tepe[izin], np.inf))


def kume_oran(satirlar, kosul, tohum=0):
    """Oran ve tohum diyaloğa göre kümeli bootstrap %95 güven aralığı.

    Bir tohumun kopyaları birbirine çok benzediği için bağımsız birim tohumdur;
    konuşma sayısıyla hesaplanan aralık gereğinden dar olur."""
    kume = {}
    for s in satirlar:
        b = kume.setdefault(s["r"]["tohum_id"], [0, 0])
        b[0] += bool(kosul(s))
        b[1] += 1
    if not kume:
        return {"oran": float("nan"), "n": 0, "n_tohum": 0, "guven_95": [float("nan"), float("nan")]}
    basari = np.array([v[0] for v in kume.values()], dtype=float)
    adet = np.array([v[1] for v in kume.values()], dtype=float)
    rng = np.random.default_rng(tohum)
    sec = rng.integers(0, len(kume), size=(BOOTSTRAP, len(kume)))
    dagilim = basari[sec].sum(axis=1) / adet[sec].sum(axis=1)
    return {
        "oran": float(basari.sum() / adet.sum()),
        "n": int(adet.sum()),
        "n_tohum": len(kume),
        "guven_95": [float(np.quantile(dagilim, 0.025)), float(np.quantile(dagilim, 0.975))],
    }


def _auc(y, s):
    """Mann-Whitney ile ROC eğrisi altı alan (bağlar yarım sayılır)."""
    y, s = np.asarray(y), np.asarray(s)
    poz, neg = s[y == 1], s[y == 0]
    if not len(poz) or not len(neg):
        return float("nan")
    fark = poz[:, None] - neg[None, :]
    return float(((fark > 0).sum() + 0.5 * (fark == 0).sum()) / fark.size)


def degerlendir(kayitlar, puan_dizileri, esik):
    """Akış ve konuşma sonu ölçütleri, alt gruplara göre kırılımlar.
    esik tek sayı ya da kayıt başına liste olabilir (çapraz doğrulamada her
    kat kendi doğrulama katında seçilen eşiği kullanır)."""
    esikler = esik if isinstance(esik, (list, tuple, np.ndarray)) else [esik] * len(kayitlar)
    satirlar = []
    for r, p, e in zip(kayitlar, puan_dizileri, esikler):
        a = alarm_turu(p, e)
        satirlar.append(
            {
                "r": r,
                "esik": e,
                "alarm": a,
                "son_puan": float(p[-1]),
                "tepe_puan": float(p.max()),
                "sure": sure_sn(r, a) if a else None,
            }
        )

    dol = [s for s in satirlar if s["r"]["etiket"] == 1]
    zor = [s for s in satirlar if s["r"]["grup"] == "zor_normal"]
    nor = [s for s in satirlar if s["r"]["grup"] == "normal"]
    yakalanan = [s for s in dol if s["alarm"]]

    def grupla(liste, anahtar):
        g = {}
        for s in liste:
            g.setdefault(s["r"][anahtar], []).append(s)
        return {
            k: round(sum(1 for s in v if s["alarm"]) / len(v), 4)
            for k, v in sorted(g.items())
        }

    y = [s["r"]["etiket"] for s in satirlar]
    son = [s["son_puan"] for s in satirlar]
    tahmin = [int(s["son_puan"] >= s["esik"]) for s in satirlar]
    dp = sum(1 for a, b in zip(y, tahmin) if a == b == 1)
    yp = sum(1 for a, b in zip(y, tahmin) if a == 0 and b == 1)
    yn = sum(1 for a, b in zip(y, tahmin) if a == 1 and b == 0)
    kesinlik = dp / (dp + yp) if dp + yp else float("nan")
    duyarlilik = dp / (dp + yn) if dp + yn else float("nan")

    return {
        "esik": sorted({float(e) for e in esikler}),
        "akis": {
            "yakalama": kume_oran(dol, lambda s: s["alarm"]),
            "talepten_once_veya_aninda": kume_oran(
                dol, lambda s: s["alarm"] and s["alarm"] <= ilk_talep_turu(s["r"])
            ),
            "ilk_60_sn_icinde": kume_oran(dol, lambda s: s["alarm"] and s["sure"] <= 60),
            "medyan_alarm_turu": float(np.median([s["alarm"] for s in yakalanan])) if yakalanan else None,
            "medyan_alarm_sn": float(np.median([s["sure"] for s in yakalanan])) if yakalanan else None,
            "yanlis_alarm_zor_normal": kume_oran(zor, lambda s: s["alarm"]),
            "yanlis_alarm_normal": kume_oran(nor, lambda s: s["alarm"]),
        },
        "konusma_sonu": {
            "roc_auc": _auc(y, son),
            "kesinlik": kesinlik,
            "duyarlilik": duyarlilik,
            "f1": 2 * kesinlik * duyarlilik / (kesinlik + duyarlilik) if dp else 0.0,
        },
        "kirilim": {
            "dolandiricilik_senaryo_yakalama": grupla(dol, "senaryo"),
            "dolandiricilik_zorluk_yakalama": grupla(dol, "zorluk"),
            "zor_normal_tur_yanlis_alarm": grupla(zor, "senaryo"),
            "asr_benzeri_yakalama": grupla(dol, "asr_benzeri"),
        },
    }


def ozet_yaz(baslik, d):
    a, k = d["akis"], d["konusma_sonu"]

    def y(o):
        return (
            f"%{100 * o['oran']:5.1f}  [%{100 * o['guven_95'][0]:.1f} - %{100 * o['guven_95'][1]:.1f}]"
            f"  ({o['n']} konuşma, {o['n_tohum']} tohum)"
        )

    esik = ", ".join(f"{e:.3f}" for e in d["esik"])
    print(f"\n== {baslik} (eşik: {esik}) ==")
    print(f"  Yakalama (arama boyunca)      : {y(a['yakalama'])}")
    print(f"  Talepten önce veya anında     : {y(a['talepten_once_veya_aninda'])}")
    print(f"  İlk 60 sn içinde              : {y(a['ilk_60_sn_icinde'])}")
    print(f"  Medyan alarm                  : {a['medyan_alarm_turu']} . tur, ~{a['medyan_alarm_sn']:.0f} sn")
    print(f"  Yanlış alarm, zor normal      : {y(a['yanlis_alarm_zor_normal'])}")
    print(f"  Yanlış alarm, sıradan arama   : {y(a['yanlis_alarm_normal'])}")
    print(
        f"  Konuşma sonu: AUC {k['roc_auc']:.3f}, kesinlik {k['kesinlik']:.3f}, "
        f"duyarlılık {k['duyarlilik']:.3f}, F1 {k['f1']:.3f}"
    )
