"""Türkçe ön eğitimli dil modeliyle dolandırıcılık sınıflandırıcısı.

Kullanım (depo kökünden):
    .venv/bin/python -m model.dil --capraz        # 6 katlı gruplu çapraz doğrulama
    .venv/bin/python -m model.dil --kat 0         # tek kat
    .venv/bin/python -m model.dil --son           # demo modeli (kat 0 doğrulama, kalan 5 kat eğitim)

Taban modelle aynı katlar ve aynı kesit (önek) örnekleri kullanılır. Her
epoch sonunda doğrulama katında akış değerlendirmesi yapılır, en iyi epoch
saklanır; test katı yalnızca en sonda puanlanır. Her katın test puanları
sonuclar/dil_katlar/<egitim>_<bicim>/ altına yazılır; yarıda kalan çapraz
doğrulama, biten katları atlayarak sürer.
"""

import argparse
import json
import math
import random
import time

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from model import ortak
from model.taban import egitim_ornekleri

KATLAR_KOK = ortak.SONUC / "dil_katlar"


def kat_klasoru(args):
    return KATLAR_KOK / f"{args.egitim}_{args.bicim}"


def tohumla(n):
    random.seed(n)
    np.random.seed(n)
    torch.manual_seed(n)
    torch.cuda.manual_seed_all(n)


class Puanlayici:
    def __init__(self, model, tok, cihaz, max_uzunluk, batch=64):
        self.model, self.tok, self.cihaz = model, tok, cihaz
        self.max_uzunluk, self.batch = max_uzunluk, batch

    @torch.no_grad()
    def __call__(self, metinler):
        self.model.eval()
        sira = np.argsort([len(m) for m in metinler])  # benzer uzunluklar aynı yığında
        cikti = np.empty(len(metinler))
        for i in range(0, len(sira), self.batch):
            idx = sira[i : i + self.batch]
            girdi = self.tok(
                [metinler[j] for j in idx],
                truncation=True,
                max_length=self.max_uzunluk,
                padding=True,
                return_tensors="pt",
            ).to(self.cihaz)
            # Tahmin tam hassasiyetle (fp32): bf16 yalnızca 2-3 anlamlı basamak
            # tutar, eşiğe yakın puanlar birbirinden ayrılamaz.
            logit = self.model(**girdi).logits.float()
            # Olasılık yerine logit farkı: sıralama aynı, ama 0,9999 civarında doyma
            # olmadığı için eşik hassas seçilebilir.
            cikti[idx] = (logit[:, 1] - logit[:, 0]).cpu().numpy()
        return cikti


def dogrulama_puani(kayitlar, puanla, bicim):
    p = ortak.akis_puanlari(kayitlar, puanla, bicim)
    esik = ortak.esik_sec(kayitlar, p)
    d = ortak.degerlendir(kayitlar, p, esik)
    a = d["akis"]
    anahtar = (a["talepten_once_veya_aninda"]["oran"], a["yakalama"]["oran"], d["konusma_sonu"]["roc_auc"])
    return anahtar, esik, d


def yiginlar(uzunluklar, token_butcesi, en_cok, rng):
    """Benzer uzunluktaki örnekleri aynı yığına koyar; yığın boyu, dolgulu
    token sayısı bütçeyi aşmayacak kadar büyür (kısa kesitlerde büyük yığın,
    GPU boşta kalmaz). Yığın sırası her epoch karışır."""
    gurultu = rng.uniform(0, 8, size=len(uzunluklar))  # aynı uzunluktakiler de karışsın
    sira = np.argsort(np.asarray(uzunluklar) + gurultu)
    sonuc, mevcut, en_uzun = [], [], 0
    for i in sira:
        u = max(en_uzun, uzunluklar[i])
        if mevcut and (u * (len(mevcut) + 1) > token_butcesi or len(mevcut) >= en_cok):
            sonuc.append(mevcut)
            mevcut, u = [], uzunluklar[i]
        mevcut.append(i)
        en_uzun = u
    if mevcut:
        sonuc.append(mevcut)
    rng.shuffle(sonuc)
    return sonuc


def egit(egitim_k, dogrulama_k, args, etiket):
    """Eğitir, en iyi epoch'u doğrulama katına göre seçer.
    Döner: (model, tokenizer, puanlayıcı, eşik, seçilen epoch, geçmiş)."""
    tohumla(args.tohum)
    rng = np.random.default_rng(args.tohum)
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X, y = egitim_ornekleri(egitim_k, args.egitim, args.bicim)
    print(f"[{etiket}] cihaz {cihaz}; eğitim kesiti {len(X)} (dolandırıcılık %{100 * np.mean(y):.1f})", flush=True)

    # strip_accents=False: uncased Türkçe modelin sözlüğü ş, ç, ğ, ö, ü içeriyor; varsayılan
    # ayar bu işaretleri silip eğitimdekinden farklı parçalar üretiyor.
    tok = AutoTokenizer.from_pretrained(args.model, strip_accents=False)
    tok.truncation_side = "left"  # uzun kesitte en son konuşulanlar kalsın
    kimlikler = tok(X, truncation=True, max_length=args.max_uzunluk)["input_ids"]  # bir kez parçala
    uzunluklar = [len(k) for k in kimlikler]
    print(
        f"[{etiket}] token uzunluğu: medyan {int(np.median(uzunluklar))}, en çok {max(uzunluklar)}",
        flush=True,
    )
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2).to(cihaz)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    yigin_sayisi = len(yiginlar(uzunluklar, args.token_butcesi, args.en_cok_yigin, np.random.default_rng(0)))
    adim_sayisi = yigin_sayisi * args.epoch
    isinma = max(1, int(0.1 * adim_sayisi))
    plan = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / isinma if s < isinma else max(0.0, (adim_sayisi - s) / (adim_sayisi - isinma))
    )
    puanla = Puanlayici(model, tok, cihaz, args.max_uzunluk)

    en_iyi, en_iyi_durum, gecmis = None, None, []
    for ep in range(1, args.epoch + 1):
        model.train()
        t0, toplam = time.time(), torch.zeros((), device=cihaz)
        for adim, idx in enumerate(yiginlar(uzunluklar, args.token_butcesi, args.en_cok_yigin, rng), start=1):
            girdi = tok.pad({"input_ids": [kimlikler[j] for j in idx]}, return_tensors="pt").to(cihaz)
            hedef = torch.tensor([y[j] for j in idx], device=cihaz)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cihaz.type == "cuda"):
                kayip = torch.nn.functional.cross_entropy(model(**girdi).logits.float(), hedef)
            kayip.backward()
            toplam += kayip.detach() * len(idx)  # .item() her adımda GPU'yu bekletir
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            plan.step()
            opt.zero_grad(set_to_none=True)
            if ep == 1 and adim == 100:
                gecen = time.time() - t0
                print(
                    f"[{etiket}] ilk 100 adım {gecen:.0f} sn; epoch başına tahmini "
                    f"{gecen / 100 * yigin_sayisi / 60:.1f} dk ({yigin_sayisi} adım), "
                    f"GPU belleği tepe {torch.cuda.max_memory_allocated() / 2**30 if cihaz.type == 'cuda' else 0:.1f} GB",
                    flush=True,
                )
        toplam = toplam.item()
        anahtar, esik, d = dogrulama_puani(dogrulama_k, puanla, args.bicim)
        gecmis.append(
            {
                "epoch": ep,
                "egitim_kaybi": toplam / len(X),
                "esik": esik,
                "talepten_once": anahtar[0],
                "yakalama": anahtar[1],
                "auc": anahtar[2],
                "yanlis_alarm_zor": d["akis"]["yanlis_alarm_zor_normal"]["oran"],
                "sure_dk": round((time.time() - t0) / 60, 1),
            }
        )
        g = gecmis[-1]
        print(
            f"[{etiket}] epoch {ep}: kayıp {g['egitim_kaybi']:.4f}  doğrulama: talepten önce %{100 * g['talepten_once']:.1f}  "
            f"yakalama %{100 * g['yakalama']:.1f}  YA-zor %{100 * g['yanlis_alarm_zor']:.1f}  AUC {g['auc']:.3f}  "
            f"({g['sure_dk']} dk)",
            flush=True,
        )
        if en_iyi is None or anahtar > en_iyi[0]:
            en_iyi = (anahtar, ep, esik)
            en_iyi_durum = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    _, ep, esik = en_iyi
    model.load_state_dict(en_iyi_durum)
    return model, tok, puanla, esik, ep, gecmis


def kat_calistir(kayitlar, f, args):
    yol = kat_klasoru(args) / f"kat{f}.json"
    if yol.exists():
        print(f"[kat {f}] zaten var, atlanıyor", flush=True)
        return
    egitim_k, dogrulama_k, test_k = ortak.kat_ayir(kayitlar, f)
    model, tok, puanla, esik, ep, gecmis = egit(egitim_k, dogrulama_k, args, f"kat {f}")
    # Doğrulama puanları da saklanır: alarm kuralı (ör. art arda iki tur) yeniden
    # eğitim gerektirmeden doğrulamada seçilip testte sınanabilsin.
    p_dog = ortak.akis_puanlari(dogrulama_k, puanla, args.bicim)
    p_test = ortak.akis_puanlari(test_k, puanla, args.bicim)
    d = ortak.degerlendir(test_k, p_test, esik)
    a = d["akis"]
    print(
        f"[kat {f}] seçilen epoch {ep}, eşik {esik:.3f} | test: yakalama %{100 * a['yakalama']['oran']:.1f}  "
        f"talepten önce %{100 * a['talepten_once_veya_aninda']['oran']:.1f}  "
        f"YA-zor %{100 * a['yanlis_alarm_zor_normal']['oran']:.1f}",
        flush=True,
    )
    yol.parent.mkdir(parents=True, exist_ok=True)
    yol.write_text(
        json.dumps(
            {
                "kat": f,
                "ayarlar": vars(args),
                "esik": esik,
                "secilen_epoch": ep,
                "gecmis": gecmis,
                "puanlar": {r["id"]: p.round(6).tolist() for r, p in zip(test_k, p_test)},
                "dogrulama_puanlar": {r["id"]: p.round(6).tolist() for r, p in zip(dogrulama_k, p_dog)},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    del model, puanla
    torch.cuda.empty_cache()


def havuzla(kayitlar, args):
    """Biten kat dosyalarını birleştirip tek değerlendirme yapar."""
    id_kayit = {r["id"]: r for r in kayitlar}
    test_k, puanlar, esikler, katlar = [], [], [], []
    dosyalar = sorted(kat_klasoru(args).glob("kat*.json"))
    for dosya in dosyalar:
        k = json.loads(dosya.read_text(encoding="utf-8"))
        f = k["kat"]
        for i, p in k["puanlar"].items():
            test_k.append(id_kayit[i])
            puanlar.append(np.asarray(p))
            esikler.append(k["esik"])
        katlar.append({"kat": f, "esik": k["esik"], "secilen_epoch": k["secilen_epoch"], "gecmis": k["gecmis"]})
    havuz = ortak.degerlendir(test_k, puanlar, esikler)
    ortak.ozet_yaz(f"{args.egitim}/{args.bicim}: {len(dosyalar)} test katı birleşik", havuz)
    kr = havuz["kirilim"]
    print("\nSenaryoya göre yakalama:", kr["dolandiricilik_senaryo_yakalama"])
    print("Zorluğa göre yakalama:", kr["dolandiricilik_zorluk_yakalama"])
    print("Zor normal türüne göre yanlış alarm:", kr["zor_normal_tur_yanlis_alarm"])
    print("Ses benzeri metinde yakalama:", kr["asr_benzeri_yakalama"])
    if len(dosyalar) < ortak.KAT_SAYISI:
        print(f"\n{len(dosyalar)}/{ortak.KAT_SAYISI} kat; sonuç dosyası yazılmadı")
        return
    yol = ortak.SONUC / f"dil_{args.egitim}_{args.bicim}.json"
    yol.write_text(
        json.dumps(
            {"yontem": "6 katlı gruplu çapraz doğrulama", "ayarlar": vars(args), "katlar": katlar, "havuz": havuz},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSonuçlar: {yol.relative_to(ortak.KOK)}")


def son_model(kayitlar, args):
    kat = ortak.katlar(kayitlar)
    egitim_k = [r for r in kayitlar if kat[r["tohum_id"]] != 0]
    dogrulama_k = [r for r in kayitlar if kat[r["tohum_id"]] == 0]
    model, tok, _, esik, ep, gecmis = egit(egitim_k, dogrulama_k, args, "demo")
    hedef = ortak.MODELLER / "dil"
    hedef.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(hedef)
    tok.save_pretrained(hedef)
    (hedef / "callwarden.json").write_text(
        json.dumps(
            {
                "esik": esik,
                "egitim": args.egitim,
                "bicim": args.bicim,
                "max_uzunluk": args.max_uzunluk,
                "secilen_epoch": ep,
                "gecmis": gecmis,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Demo modeli: models/dil/ (epoch {ep}, eşik {esik:.3f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="dbmdz/bert-base-turkish-128k-uncased")
    ap.add_argument("--epoch", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--token-butcesi", type=int, default=4096, help="yığın başına dolgulu token sınırı")
    ap.add_argument("--en-cok-yigin", type=int, default=32, help="yığın başına en çok örnek")
    ap.add_argument("--max-uzunluk", type=int, default=512)
    ap.add_argument("--tohum", type=int, default=42)
    ap.add_argument("--egitim", default="onek2", choices=["onek", "onek2"], help="kesit etiketleme kuralı")
    ap.add_argument("--bicim", default="etiketli", choices=["etiketli", "A", "birlesik"], help="metin biçimi")
    secim = ap.add_mutually_exclusive_group(required=True)
    secim.add_argument("--kat", type=int)
    secim.add_argument("--capraz", action="store_true")
    secim.add_argument("--son", action="store_true")
    secim.add_argument("--havuz", action="store_true", help="yalnızca biten katları birleştir")
    args = ap.parse_args()

    kayitlar = ortak.yukle()
    if args.son:
        son_model(kayitlar, args)
    elif args.havuz:
        havuzla(kayitlar, args)
    elif args.kat is not None:
        kat_calistir(kayitlar, args.kat, args)
    else:
        for f in range(ortak.KAT_SAYISI):
            kat_calistir(kayitlar, f, args)
        havuzla(kayitlar, args)


if __name__ == "__main__":
    main()
