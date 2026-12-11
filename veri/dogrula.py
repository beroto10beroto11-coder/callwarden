"""Tohum diyalogları denetler: biçim, yer tutucular, dağılımlar ve birbirine fazla benzeyen tohumlar.

Kullanım: python3 -m veri.dogrula   (depo kökünden)
Çıkış kodu 0 değilse düzeltilmesi gereken hata var demektir.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from veri.senaryolar import DOLANDIRICILIK, NORMAL, SINYALLER, ZOR_NORMAL

TOHUM = Path(__file__).parent / "tohum"
YER_TUTUCULAR = {
    "MAGDUR_HITAP", "MAGDUR_AD", "ARAYAN_AD", "YAKIN", "YAKIN_AD", "BANKA", "KARGO",
    "OPERATOR", "SIRKET", "SEHIR", "TUTAR", "NUMARA", "TARIH", "SAAT",
}
YASAKLI = re.compile(r"\b(claude|anthropic|openai|chatgpt|gpt|gemini|google|copilot|llama|mistral)\b", re.I)
BENZERLIK_ESIGI = 0.55  # aynı senaryodaki iki tohumun kelime kümesi Jaccard benzerliği


def grup(senaryo: str) -> str | None:
    if senaryo in DOLANDIRICILIK:
        return "dolandiricilik"
    if senaryo in ZOR_NORMAL:
        return "zor_normal"
    if senaryo in NORMAL:
        return "normal"
    return None


def yukle() -> list[dict]:
    kayitlar = []
    for f in sorted(TOHUM.glob("*.jsonl")):
        for no, satir in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if satir.strip():
                d = json.loads(satir)
                d["_kaynak"] = f"{f.name}:{no}"
                kayitlar.append(d)
    return kayitlar


def denetle(d: dict) -> list[str]:
    h = []
    g = grup(d.get("senaryo", ""))
    if g is None:
        h.append(f"bilinmeyen senaryo: {d.get('senaryo')}")
    beklenen = 1 if g == "dolandiricilik" else 0
    if d.get("etiket") != beklenen:
        h.append(f"etiket {d.get('etiket')} ama {g} için {beklenen} olmalı")
    if d.get("zorluk") not in {"kolay", "orta", "zor"}:
        h.append(f"geçersiz zorluk: {d.get('zorluk')}")
    if d.get("son") not in {"uyum", "tereddut", "kapatti", "normal"}:
        h.append(f"geçersiz son: {d.get('son')}")
    k = d.get("konusma") or []
    if not 8 <= len(k) <= 16:
        h.append(f"{len(k)} tur (8-16 olmalı)")
    for i, t in enumerate(k):
        if t.get("k") not in {"A", "B"} or not t.get("m"):
            h.append(f"tur {i}: k/m eksik")
        if t.get("k") == "A":
            s = t.get("s")
            if not isinstance(s, list) or any(x not in SINYALLER for x in s):
                h.append(f"tur {i}: geçersiz sinyal listesi {s}")
        elif "s" in t:
            h.append(f"tur {i}: B turunda s olmamalı")
        for yt in re.findall(r"\{([^}]*)\}", t.get("m", "")):
            if yt not in YER_TUTUCULAR:
                h.append(f"tur {i}: bilinmeyen yer tutucu {{{yt}}}")
        if YASAKLI.search(t.get("m", "")):
            h.append(f"tur {i}: yasaklı marka adı")
    return h


def kelimeler(d: dict) -> set[str]:
    metin = " ".join(t["m"] for t in d.get("konusma", []))
    metin = re.sub(r"\{[^}]*\}", " ", metin.lower())
    return set(re.findall(r"\w+", metin))


def main() -> int:
    kayitlar = yukle()
    hata = 0
    idler = Counter(d.get("id") for d in kayitlar)
    for i, n in idler.items():
        if n > 1:
            print(f"HATA tekrarlanan id: {i} ({n} kez)")
            hata = 1
    for d in kayitlar:
        for h in denetle(d):
            print(f"HATA {d['_kaynak']} {d.get('id')}: {h}")
            hata = 1

    print(f"\nToplam tohum: {len(kayitlar)}")
    for g in ["dolandiricilik", "zor_normal", "normal"]:
        alt = [d for d in kayitlar if grup(d.get("senaryo", "")) == g]
        print(f"  {g:15} {len(alt):4}  zorluk {dict(Counter(d.get('zorluk') for d in alt))}"
              f"  son {dict(Counter(d.get('son') for d in alt))}")
    print("Senaryo başına:", dict(sorted(Counter(d.get("senaryo") for d in kayitlar).items())))

    # Aynı senaryoda birbirine çok benzeyen tohumlar: bunlar eğitim/test ayrımında sızıntı yaratır
    senaryoya_gore = defaultdict(list)
    for d in kayitlar:
        senaryoya_gore[d.get("senaryo")].append(d)
    benzer = []
    for s, liste in senaryoya_gore.items():
        for a, b in combinations(liste, 2):
            ka, kb = kelimeler(a), kelimeler(b)
            j = len(ka & kb) / max(1, len(ka | kb))
            if j >= BENZERLIK_ESIGI:
                benzer.append((j, a["id"], b["id"]))
    if benzer:
        print(f"\nUYARI: {len(benzer)} tohum çifti fazla benzer (Jaccard ≥ {BENZERLIK_ESIGI}):")
        for j, a, b in sorted(benzer, reverse=True)[:20]:
            print(f"  {j:.2f}  {a}  {b}")
    else:
        print(f"\nFazla benzer tohum çifti yok (Jaccard eşiği {BENZERLIK_ESIGI}).")
    return hata


if __name__ == "__main__":
    sys.exit(main())
