"""Türkçe ön eğitimli dil modeliyle dolandırıcılık sınıflandırıcısı.

Kullanım (depo kökünden):
    .venv/bin/python -m model.dil --capraz        # 6 katlı gruplu çapraz doğrulama
    .venv/bin/python -m model.dil --kat 0         # tek kat
    .venv/bin/python -m model.dil --son           # demo modeli (kat 0 doğrulama, kalan 5 kat eğitim)

Taban modelle aynı katlar ve aynı kesit (önek) örnekleri kullanılır. Her
epoch sonunda doğrulama katında akış değerlendirmesi yapılır, en iyi epoch
saklanır; test katı yalnızca en sonda puanlanır. Her katın test puanları
sonuclar/dil_katlar/ altına yazılır; yarıda kalan çapraz doğrulama, biten
katları atlayarak sürer.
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

BICIM = "etiketli"
KAT_KLASOR = ortak.SONUC / "dil_katlar"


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
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.cihaz.type == "cuda"):
                logit = self.model(**girdi).logits.float()
            cikti[idx] = torch.softmax(logit, dim=-1)[:, 1].cpu().numpy()
        return cikti


def dogrulama_puani(kayitlar, puanla):
    p = ortak.akis_puanlari(kayitlar, puanla, BICIM)
    esik = ortak.esik_sec(kayitlar, p)
    d = ortak.degerlendir(kayitlar, p, esik)
    a = d["akis"]
    anahtar = (a["talepten_once_veya_aninda"]["oran"], a["yakalama"]["oran"], d["konusma_sonu"]["roc_auc"])
    return anahtar, esik, d


def egit(egitim_k, dogrulama_k, args, etiket):
    """Eğitir, en iyi epoch'u doğrulama katına göre seçer.
    Döner: (model, tokenizer, puanlayıcı, eşik, seçilen epoch, geçmiş)."""
    tohumla(args.tohum)
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X, y = egitim_ornekleri(egitim_k, "onek", BICIM)
    print(f"[{etiket}] cihaz {cihaz}; eğitim kesiti {len(X)} (dolandırıcılık %{100 * np.mean(y):.1f})", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.truncation_side = "left"  # uzun kesitte en son konuşulanlar kalsın
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2).to(cihaz)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    adim_sayisi = math.ceil(len(X) / (args.batch * args.biriktir)) * args.epoch
    isinma = max(1, int(0.1 * adim_sayisi))
    plan = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / isinma if s < isinma else max(0.0, (adim_sayisi - s) / (adim_sayisi - isinma))
    )
    puanla = Puanlayici(model, tok, cihaz, args.max_uzunluk)

    en_iyi, en_iyi_durum, gecmis = None, None, []
    for ep in range(1, args.epoch + 1):
        model.train()
        t0, toplam = time.time(), 0.0
        sira = np.random.permutation(len(X))
        for i in range(0, len(sira), args.batch):
            idx = sira[i : i + args.batch]
            girdi = tok(
                [X[j] for j in idx], truncation=True, max_length=args.max_uzunluk, padding=True, return_tensors="pt"
            ).to(cihaz)
            hedef = torch.tensor([y[j] for j in idx], device=cihaz)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cihaz.type == "cuda"):
                kayip = torch.nn.functional.cross_entropy(model(**girdi).logits.float(), hedef)
            (kayip / args.biriktir).backward()
            toplam += kayip.item() * len(idx)
            if (i // args.batch + 1) % args.biriktir == 0 or i + args.batch >= len(sira):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                plan.step()
                opt.zero_grad(set_to_none=True)
        anahtar, esik, d = dogrulama_puani(dogrulama_k, puanla)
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
    yol = KAT_KLASOR / f"kat{f}.json"
    if yol.exists():
        print(f"[kat {f}] zaten var, atlanıyor", flush=True)
        return
    egitim_k, dogrulama_k, test_k = ortak.kat_ayir(kayitlar, f)
    model, tok, puanla, esik, ep, gecmis = egit(egitim_k, dogrulama_k, args, f"kat {f}")
    p_test = ortak.akis_puanlari(test_k, puanla, BICIM)
    d = ortak.degerlendir(test_k, p_test, esik)
    a = d["akis"]
    print(
        f"[kat {f}] seçilen epoch {ep}, eşik {esik:.3f} | test: yakalama %{100 * a['yakalama']['oran']:.1f}  "
        f"talepten önce %{100 * a['talepten_once_veya_aninda']['oran']:.1f}  "
        f"YA-zor %{100 * a['yanlis_alarm_zor_normal']['oran']:.1f}",
        flush=True,
    )
    KAT_KLASOR.mkdir(parents=True, exist_ok=True)
    yol.write_text(
        json.dumps(
            {
                "kat": f,
                "ayarlar": vars(args),
                "esik": esik,
                "secilen_epoch": ep,
                "gecmis": gecmis,
                "puanlar": {r["id"]: p.round(5).tolist() for r, p in zip(test_k, p_test)},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    del model, puanla
    torch.cuda.empty_cache()


def havuzla(kayitlar):
    """Bütün kat dosyalarını birleştirip tek değerlendirme yapar."""
    id_kayit = {r["id"]: r for r in kayitlar}
    test_k, puanlar, esikler, katlar = [], [], [], []
    for f in range(ortak.KAT_SAYISI):
        k = json.loads((KAT_KLASOR / f"kat{f}.json").read_text(encoding="utf-8"))
        for i, p in k["puanlar"].items():
            test_k.append(id_kayit[i])
            puanlar.append(np.asarray(p))
            esikler.append(k["esik"])
        katlar.append({"kat": f, "esik": k["esik"], "secilen_epoch": k["secilen_epoch"], "gecmis": k["gecmis"]})
    havuz = ortak.degerlendir(test_k, puanlar, esikler)
    ortak.ozet_yaz("ÇAPRAZ DOĞRULAMA, 6 test katı birleşik", havuz)
    kr = havuz["kirilim"]
    print("\nSenaryoya göre yakalama:", kr["dolandiricilik_senaryo_yakalama"])
    print("Zorluğa göre yakalama:", kr["dolandiricilik_zorluk_yakalama"])
    print("Zor normal türüne göre yanlış alarm:", kr["zor_normal_tur_yanlis_alarm"])
    print("Ses benzeri metinde yakalama:", kr["asr_benzeri_yakalama"])
    (ortak.SONUC / "dil.json").write_text(
        json.dumps({"yontem": "6 katlı gruplu çapraz doğrulama", "katlar": katlar, "havuz": havuz}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("\nSonuçlar: sonuclar/dil.json")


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
            {"esik": esik, "bicim": BICIM, "max_uzunluk": args.max_uzunluk, "secilen_epoch": ep, "gecmis": gecmis},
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
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--biriktir", type=int, default=2, help="gradyan biriktirme adımı")
    ap.add_argument("--max-uzunluk", type=int, default=512)
    ap.add_argument("--tohum", type=int, default=42)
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
        havuzla(kayitlar)
    elif args.kat is not None:
        kat_calistir(kayitlar, args.kat, args)
    else:
        for f in range(ortak.KAT_SAYISI):
            kat_calistir(kayitlar, f, args)
        havuzla(kayitlar)


if __name__ == "__main__":
    main()
