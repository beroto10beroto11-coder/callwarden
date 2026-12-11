"""Ağ verisi (arama üst verisi) benzetimi.

Operatörün konuşma içeriğine bakmadan bildiği bilgiler, her arama için arama
türüne bağlı dağılımlardan üretilir. Gerçek ağ verisi elimizde olmadığı için
bunlar VARSAYIMDIR; ağ katmanının katkısı tamamen bu varsayımlara bağlıdır.
Bu yüzden iki set var:

  temel     : makul gördüğümüz değerler
  kotumser  : dolandırıcılar uyum sağlamış (kiralık eski hatlar, kurumsal
              görünümlü numaralar, az arama yapan dikkatli hatlar, tanıdık
              numarayı taklit), gerçek aramalar daha "şüpheli" görünüyor
              (banka personeli cep telefonundan, yakın yeni numaradan arıyor)

Gerçekçi zorluklar her iki sette de var: kuryeler bireysel numaradan günde
onlarca kişiyi arar; satış çağrı merkezleri çok arar, az cevaplanır, şikâyet
alır; dolandırıcıların bir kısmı başkası adına kayıtlı eski hat kullanır
(Nisan 2025 operasyonunda 450 bin hat ele geçirildi).

Özellikler:
  hat_turu      kurumsal (kayıtlı kurum hattı) / bireysel / sabit / gizli
  hat_yasi_gun  hattın aktif olduğu gün sayısı
  arama_24s     hattın son 24 saatte aradığı farklı numara sayısı
  cevap_orani   hattın son 24 saatteki aramalarının cevaplanma oranı
  rehberde      arayan, aranan kişinin rehberinde kayıtlı mı (cihazdan)
  sikayet       numara hakkındaki şikâyet sayısı
  onceki_arama  bu hat bu kişiyi daha önce kaç kez aradı

Kullanım:
    python3 -m veri.ag            # varsayım tablosu ve üretilen verinin özeti
"""

import copy
import hashlib

import numpy as np

HAT_TURLERI = ["kurumsal", "bireysel", "sabit", "gizli"]

# Lognormal karışımları: (ağırlık, medyan, log ölçeğinde sigma)
_DOLANDIRICI = {
    "hat": {"kurumsal": 0.08, "bireysel": 0.80, "sabit": 0.05, "gizli": 0.07},
    "yas": [(0.55, 12, 1.0), (0.45, 900, 0.8)],  # yeni hat / kiralık eski hat
    "arama": [(0.7, 60, 0.7), (0.3, 8, 0.6)],  # toplu arayan / dikkatli
    "cevap": (3, 5),
    "rehber": 0.02,
    "sikayet": 0.8,
    "onceki": 0.03,
}

TEMEL = {
    "dolandiricilik": _DOLANDIRICI,
    "gercek_banka": {
        "hat": {"kurumsal": 0.80, "bireysel": 0.15, "sabit": 0.05},
        "yas": [(1.0, 2000, 0.6)],
        "arama": [(0.8, 150, 0.6), (0.2, 25, 0.6)],
        "cevap": (4, 4),
        "rehber": 0.10,
        "sikayet": 0.3,
        "onceki": 0.40,
    },
    "kargo_kurye": {
        "hat": {"kurumsal": 0.25, "bireysel": 0.75},
        "yas": [(0.8, 700, 0.8), (0.2, 30, 0.9)],
        "arama": [(1.0, 45, 0.6)],
        "cevap": (5, 3),
        "rehber": 0.02,
        "sikayet": 0.2,
        "onceki": 0.10,
    },
    "hastane_randevu": {
        "hat": {"kurumsal": 0.85, "sabit": 0.10, "bireysel": 0.05},
        "yas": [(1.0, 2500, 0.5)],
        "arama": [(1.0, 80, 0.6)],
        "cevap": (5, 3),
        "rehber": 0.05,
        "sikayet": 0.1,
        "onceki": 0.30,
    },
    "aile_para": {
        "hat": {"bireysel": 0.95, "sabit": 0.05},
        "yas": [(0.9, 1500, 0.7), (0.1, 20, 1.0)],
        "arama": [(1.0, 5, 0.6)],
        "cevap": (8, 2),
        "rehber": 0.90,
        "sikayet": 0.0,
        "onceki": 0.90,
    },
    "operator_satis": {
        "hat": {"kurumsal": 0.70, "bireysel": 0.30},
        "yas": [(0.7, 1500, 0.7), (0.3, 90, 0.9)],
        "arama": [(1.0, 200, 0.6)],
        "cevap": (2, 5),
        "rehber": 0.0,
        "sikayet": 1.0,
        "onceki": 0.10,
    },
    "resmi_bilgilendirme": {
        "hat": {"kurumsal": 0.80, "sabit": 0.15, "bireysel": 0.05},
        "yas": [(1.0, 3000, 0.5)],
        "arama": [(1.0, 100, 0.7)],
        "cevap": (4, 4),
        "rehber": 0.03,
        "sikayet": 0.2,
        "onceki": 0.10,
    },
    "sigorta_satis": {
        "hat": {"kurumsal": 0.50, "bireysel": 0.50},
        "yas": [(0.7, 1200, 0.8), (0.3, 60, 0.9)],
        "arama": [(1.0, 120, 0.6)],
        "cevap": (2, 5),
        "rehber": 0.0,
        "sikayet": 0.8,
        "onceki": 0.05,
    },
    "avukat_gercek": {
        "hat": {"bireysel": 0.60, "sabit": 0.40},
        "yas": [(1.0, 2500, 0.6)],
        "arama": [(1.0, 10, 0.7)],
        "cevap": (6, 3),
        "rehber": 0.15,
        "sikayet": 0.0,
        "onceki": 0.20,
    },
    "yakin_sohbet": {  # aile_sohbet, arkadas_sohbet
        "hat": {"bireysel": 0.97, "sabit": 0.03},
        "yas": [(0.95, 1500, 0.7), (0.05, 20, 1.0)],
        "arama": [(1.0, 4, 0.6)],
        "cevap": (8, 2),
        "rehber": 0.92,
        "sikayet": 0.0,
        "onceki": 0.90,
    },
    "is_arama": {
        "hat": {"bireysel": 0.6, "kurumsal": 0.2, "sabit": 0.2},
        "yas": [(1.0, 1500, 0.8)],
        "arama": [(1.0, 15, 0.7)],
        "cevap": (6, 3),
        "rehber": 0.5,
        "sikayet": 0.05,
        "onceki": 0.6,
    },
    "esnaf_siparis": {
        "hat": {"bireysel": 0.5, "sabit": 0.4, "kurumsal": 0.1},
        "yas": [(1.0, 2000, 0.7)],
        "arama": [(1.0, 10, 0.7)],
        "cevap": (7, 3),
        "rehber": 0.6,
        "sikayet": 0.0,
        "onceki": 0.7,
    },
}


def _kotumser():
    v = copy.deepcopy(TEMEL)
    v["dolandiricilik"].update(
        {
            "hat": {"kurumsal": 0.20, "bireysel": 0.70, "sabit": 0.05, "gizli": 0.05},
            "yas": [(0.30, 15, 1.0), (0.70, 1200, 0.8)],
            "arama": [(0.5, 40, 0.7), (0.5, 6, 0.6)],
            "cevap": (4, 5),
            "rehber": 0.06,
            "sikayet": 0.4,
            "onceki": 0.05,
        }
    )
    # "Yakınınız kaza geçirdi": tanıdık numara taklit ediliyor.
    v["dolandiricilik_yakin_kaza"] = copy.deepcopy(v["dolandiricilik"])
    v["dolandiricilik_yakin_kaza"]["rehber"] = 0.15
    v["gercek_banka"]["hat"] = {"kurumsal": 0.65, "bireysel": 0.30, "sabit": 0.05}
    v["aile_para"]["rehber"] = 0.75
    v["aile_para"]["yas"] = [(0.75, 1500, 0.7), (0.25, 20, 1.0)]
    v["kargo_kurye"]["yas"] = [(0.6, 700, 0.8), (0.4, 30, 0.9)]
    return v


VARSAYIMLAR = {"temel": TEMEL, "kotumser": _kotumser()}


def profil_adi(kayit, varsayim):
    if kayit["etiket"] == 1:
        ozel = f"dolandiricilik_{kayit['senaryo']}"
        return ozel if ozel in VARSAYIMLAR[varsayim] else "dolandiricilik"
    if kayit["senaryo"] in ("aile_sohbet", "arkadas_sohbet"):
        return "yakin_sohbet"
    return kayit["senaryo"]


def _rng(kimlik, varsayim):
    tohum = int.from_bytes(hashlib.sha256(f"{varsayim}:{kimlik}".encode()).digest()[:8], "little")
    return np.random.default_rng(tohum)


def _karisim(rng, bilesenler):
    agirlik = np.array([b[0] for b in bilesenler], dtype=float)
    _, medyan, sigma = bilesenler[rng.choice(len(bilesenler), p=agirlik / agirlik.sum())]
    return float(rng.lognormal(np.log(medyan), sigma))


def ag_verisi(kayit, varsayim="temel"):
    """Bir arama için ağ verisi. Aynı arama ve varsayım için hep aynı sonuç."""
    p = VARSAYIMLAR[varsayim][profil_adi(kayit, varsayim)]
    rng = _rng(kayit["id"], varsayim)
    turler = list(p["hat"])
    olasilik = np.array([p["hat"][t] for t in turler])
    onceki = rng.random() < p["onceki"]
    return {
        "hat_turu": turler[rng.choice(len(turler), p=olasilik / olasilik.sum())],
        "hat_yasi_gun": max(1, int(round(_karisim(rng, p["yas"])))),
        "arama_24s": max(1, int(round(_karisim(rng, p["arama"])))),
        "cevap_orani": round(float(rng.beta(*p["cevap"])), 3),
        "rehberde": bool(rng.random() < p["rehber"]),
        "sikayet": int(rng.poisson(p["sikayet"])),
        "onceki_arama": int(1 + rng.poisson(3)) if onceki else 0,
    }


OZELLIK_ADLARI = [f"hat_{t}" for t in HAT_TURLERI] + [
    "log_hat_yasi",
    "log_arama_24s",
    "cevap_orani",
    "rehberde",
    "sikayet",
    "log_onceki_arama",
]


def ozellik_vektoru(a):
    return [float(a["hat_turu"] == t) for t in HAT_TURLERI] + [
        float(np.log1p(a["hat_yasi_gun"])),
        float(np.log1p(a["arama_24s"])),
        a["cevap_orani"],
        float(a["rehberde"]),
        float(a["sikayet"]),
        float(np.log1p(a["onceki_arama"])),
    ]


def ozellik_matrisi(kayitlar, varsayim):
    return np.array([ozellik_vektoru(ag_verisi(r, varsayim)) for r in kayitlar])


def _ozet():
    from model import ortak

    kayitlar = ortak.yukle()
    for varsayim in VARSAYIMLAR:
        print(f"\n== {varsayim} ==")
        print(f"{'profil':26} {'n':>5} {'kurumsal':>8} {'bireysel':>8} {'yaş(med)':>8} {'arama(med)':>10} {'cevap':>6} {'rehber':>6} {'şikâyet':>7}")
        gruplar = {}
        for r in kayitlar:
            gruplar.setdefault(profil_adi(r, varsayim), []).append(ag_verisi(r, varsayim))
        for ad, liste in sorted(gruplar.items()):
            print(
                f"{ad:26} {len(liste):5d} {np.mean([a['hat_turu'] == 'kurumsal' for a in liste]):8.2f} "
                f"{np.mean([a['hat_turu'] == 'bireysel' for a in liste]):8.2f} "
                f"{np.median([a['hat_yasi_gun'] for a in liste]):8.0f} {np.median([a['arama_24s'] for a in liste]):10.0f} "
                f"{np.mean([a['cevap_orani'] for a in liste]):6.2f} {np.mean([a['rehberde'] for a in liste]):6.2f} "
                f"{np.mean([a['sikayet'] for a in liste]):7.2f}"
            )


if __name__ == "__main__":
    _ozet()
