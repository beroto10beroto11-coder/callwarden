"""Tohum diyalogları çoğaltır ve tohum düzeyinde eğitim / doğrulama / test ayrımı yapar.

Kullanım: python3 -m veri.cogalt [--kopya 10] [--tohum 42]   (depo kökünden)
Çıktı:    veri/uretilen/diyaloglar.jsonl

Neden tohum düzeyinde ayrım: bir tohumun kopyaları yalnızca isim, tutar ve kurum adlarında
farklıdır. Kopyalar hem eğitimde hem testte olursa model konuşmayı ezberler ve test sonucu
olduğundan iyi çıkar. Bu yüzden her senaryonun tohumları önce ayrılır, sonra çoğaltılır.

İsimler, banka ve şirket adları kurmacadır.
"""
import argparse
import json
import random
import re
from pathlib import Path

from veri.dogrula import grup, yukle

CIKTI = Path(__file__).parent / "uretilen" / "diyaloglar.jsonl"

KADIN = ["Ayşe", "Fatma", "Emine", "Hatice", "Zeynep", "Elif", "Meryem", "Şerife", "Sultan", "Hacer",
         "Gülsüm", "Nuran", "Sevim", "Nermin", "Selma", "Aynur", "Filiz", "Derya", "Esra", "Merve"]
ERKEK = ["Mehmet", "Mustafa", "Ahmet", "Ali", "Hüseyin", "Hasan", "İbrahim", "İsmail", "Osman", "Yusuf",
         "Ramazan", "Halil", "Süleyman", "Kemal", "Erol", "Necati", "Cengiz", "Murat", "Emre", "Burak"]
GENC_KADIN = ["Elif", "Zeynep", "Ecrin", "Defne", "Ebrar", "Selin", "İrem", "Buse", "Nisa", "Ceren"]
GENC_ERKEK = ["Emre", "Burak", "Kerem", "Yiğit", "Eren", "Arda", "Can", "Berk", "Alperen", "Furkan"]
SOYAD = ["Yılmaz", "Kaya", "Demir", "Şahin", "Çelik", "Yıldız", "Yıldırım", "Öztürk", "Aydın", "Özdemir",
         "Arslan", "Doğan", "Kılıç", "Aslan", "Çetin", "Kara", "Koç", "Kurt", "Özkan", "Şimşek",
         "Polat", "Korkmaz", "Erdem", "Aksoy", "Güneş", "Tekin", "Bulut", "Uçar", "Duman", "Karaca"]
BANKA = ["Yıldız Bank", "Kuzey Bankası", "Liman Bank", "Çınar Katılım", "Sedef Bankası",
         "Mavi Bank", "Pusula Bankası", "Anka Katılım"]
KARGO = ["Kanat Kargo", "Martı Kargo", "Yol Kargo", "Ekspres Kargo", "Rüzgar Kargo", "Atlas Lojistik"]
OPERATOR = ["Atlas Mobil", "Pusula GSM", "Deniz Telekom", "Ufuk Mobil"]
SIRKET = ["Kalkan Sigorta", "Mercan Yatırım", "Ufuk Menkul", "Lale Market", "Kardelen Eczanesi",
          "Çağ Elektrik", "Toprak Sigorta", "Zirve Yatırım", "Akça Ticaret", "Nehir Mobilya"]
SEHIR = ["İstanbul", "Ankara", "İzmir", "Bursa", "Antalya", "Konya", "Adana", "Kayseri", "Samsun",
         "Eskişehir", "Trabzon", "Malatya", "Manisa", "Aydın", "Denizli", "Erzurum", "Sivas", "Van"]
AYLAR = ["Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran", "Temmuz", "Ağustos", "Eylül", "Ekim",
         "Kasım", "Aralık"]
DOLGU = ["ııı", "şey", "yani", "hani", "ee"]
# Düşürülürse anlamı tersine çeviren kelimeler (olumsuzluk, soru, karşıtlık): asla düşürülmez
KORUNAN = {"değil", "değilim", "değilsiniz", "yok", "hayır", "asla", "sakın", "ama", "fakat",
           "mı", "mi", "mu", "mü", "kimseye", "hiç", "hiçbir"}


def tutar(r: random.Random, g: str) -> str:
    if g == "dolandiricilik":
        n = r.choice([r.randint(2, 99) * 500, r.randint(10, 95) * 5000, r.randint(10, 85) * 10000])
    else:
        n = r.choice([r.randint(1, 60) * 50, r.randint(2, 80) * 500, r.randint(5, 60) * 1000])
    return f"{n:,}".replace(",", ".")


def numara(r: random.Random) -> str:
    return r.choice([
        f"{r.randint(2023, 2026)}/{r.randint(1000, 99999)}",
        str(r.randint(10**7, 10**9 - 1)),
        f"{r.choice('ABCDEFHKMT')}{r.randint(100000, 999999)}",
        f"{r.randint(100, 999)} {r.randint(100, 999)} {r.randint(10, 99)}",
    ])


def degerler(r: random.Random, g: str) -> dict[str, str]:
    kadin = r.random() < 0.55
    ad = r.choice(KADIN if kadin else ERKEK)
    soyad = r.choice(SOYAD)
    hitap = r.choice(["Hanım", "Hanım", "Hanım", "Teyze", "Abla"] if kadin else ["Bey", "Bey", "Bey", "Amca", "Abi"])
    arayan = f"{r.choice(KADIN + ERKEK)} {r.choice(SOYAD)}"
    yakin_erkek = r.random() < 0.5
    yakin_ad = r.choice(GENC_ERKEK if yakin_erkek else GENC_KADIN)
    yakin_rol = r.choice(["oğlunuz", "torununuz", "yeğeniniz"] if yakin_erkek else ["kızınız", "torununuz", "yeğeniniz"])
    return {
        "MAGDUR_HITAP": f"{ad} {hitap}",
        "MAGDUR_AD": f"{ad} {soyad}",
        "ARAYAN_AD": arayan,
        "YAKIN": f"{yakin_rol} {yakin_ad}",
        "YAKIN_AD": yakin_ad,
        "BANKA": r.choice(BANKA),
        "KARGO": r.choice(KARGO),
        "OPERATOR": r.choice(OPERATOR),
        "SIRKET": r.choice(SIRKET),
        "SEHIR": r.choice(SEHIR),
        "TUTAR": tutar(r, g),
        "NUMARA": numara(r),
        "TARIH": f"{r.randint(1, 28)} {r.choice(AYLAR)}",
        "SAAT": f"{r.randint(8, 19)}.{r.choice(['00', '15', '30', '45'])}",
    }


def gurultu(metin: str, r: random.Random, noktalamasiz: bool) -> str:
    """Konuşma tanıma çıktısına benzetme: noktalama yok, küçük harf, ara sıra düşen kelime veya dolgu."""
    if noktalamasiz:
        metin = re.sub(r"[^\w\s']", " ", metin.replace("I", "ı").replace("İ", "i").lower())
    kelimeler = []
    for k in metin.split():
        sade = re.sub(r"[^\w]", "", k.replace("I", "ı").replace("İ", "i").lower())
        if sade not in KORUNAN and r.random() < 0.02:
            continue
        kelimeler.append(k)
        if noktalamasiz and r.random() < 0.02:
            kelimeler.append(r.choice(DOLGU))
    return " ".join(kelimeler) if kelimeler else metin


def doldur(metin: str, d: dict[str, str]) -> str:
    return re.sub(r"\{([A-Z_]+)\}", lambda m: d[m.group(1)], metin)


def ayir(tohumlar: list[dict], r: random.Random) -> dict[str, str]:
    """Her senaryonun tohumlarını karıştırıp yaklaşık %70 eğitim, %15 doğrulama, %15 test ayırır."""
    ayrim = {}
    senaryolar = sorted({t["senaryo"] for t in tohumlar})
    for s in senaryolar:
        liste = sorted(t["id"] for t in tohumlar if t["senaryo"] == s)
        r.shuffle(liste)
        n_test = max(1, round(len(liste) * 0.15))
        n_dog = max(1, round(len(liste) * 0.15))
        for i, tid in enumerate(liste):
            ayrim[tid] = "test" if i < n_test else ("dogrulama" if i < n_test + n_dog else "egitim")
    return ayrim


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kopya", type=int, default=10, help="tohum başına üretilecek diyalog sayısı")
    ap.add_argument("--tohum", type=int, default=42, help="rastgelelik tohumu (tekrarlanabilirlik)")
    a = ap.parse_args()

    r = random.Random(a.tohum)
    tohumlar = yukle()
    ayrim = ayir(tohumlar, r)

    CIKTI.parent.mkdir(parents=True, exist_ok=True)
    sayac = {}
    with CIKTI.open("w", encoding="utf-8") as f:
        for t in tohumlar:
            g = grup(t["senaryo"])
            for v in range(a.kopya):
                d = degerler(r, g)
                noktalamasiz = v % 2 == 1  # kopyaların yarısı konuşma tanıma çıktısı gibi
                konusma = [{"k": tur["k"], "m": gurultu(doldur(tur["m"], d), r, noktalamasiz),
                            **({"s": tur["s"]} if tur["k"] == "A" else {})} for tur in t["konusma"]]
                kayit = {
                    "id": f"{t['id']}-v{v:02d}", "tohum_id": t["id"], "senaryo": t["senaryo"], "grup": g,
                    "etiket": t["etiket"], "zorluk": t["zorluk"], "son": t["son"],
                    "ayrim": ayrim[t["id"]], "asr_benzeri": noktalamasiz, "konusma": konusma,
                }
                f.write(json.dumps(kayit, ensure_ascii=False) + "\n")
                anahtar = (ayrim[t["id"]], t["etiket"])
                sayac[anahtar] = sayac.get(anahtar, 0) + 1

    print(f"yazıldı: {CIKTI}")
    for ay in ["egitim", "dogrulama", "test"]:
        print(f"  {ay:10} dolandırıcılık {sayac.get((ay, 1), 0):5}   değil {sayac.get((ay, 0), 0):5}")


if __name__ == "__main__":
    main()
