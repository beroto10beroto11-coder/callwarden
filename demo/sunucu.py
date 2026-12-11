"""CallWarden web demosu.

Çalıştırma (depo kökünden):
    .venv/bin/python -m demo.sunucu
Sonra tarayıcıda: http://127.0.0.1:8000
"""

import argparse
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from demo import motor

STATIK = Path(__file__).resolve().parent / "static"

app = FastAPI(title="CallWarden demo", docs_url=None, redoc_url=None)
app.mount("/static", StaticFiles(directory=STATIK), name="static")


class Tur(BaseModel):
    k: Literal["A", "B"]
    m: str = Field(min_length=1, max_length=600)


class AgVerisi(BaseModel):
    hat_turu: Literal["kurumsal", "bireysel", "sabit", "gizli"]
    hat_yasi_gun: int = Field(ge=1, le=20000)
    arama_24s: int = Field(ge=1, le=5000)
    cevap_orani: float = Field(ge=0, le=1)
    rehberde: bool
    sikayet: int = Field(ge=0, le=1000)
    onceki_arama: int = Field(ge=0, le=1000)


class PuanlaIstegi(BaseModel):
    konusma: list[Tur] = Field(min_length=1, max_length=40)
    ag: AgVerisi


# Serbest denemede seçilebilecek arayan profilleri (örnek değerler).
AG_SABLONLARI = {
    "bilinmeyen_yeni": {
        "ad": "Bilinmeyen numara, yeni hat",
        "ag": {"hat_turu": "bireysel", "hat_yasi_gun": 9, "arama_24s": 85, "cevap_orani": 0.32, "rehberde": False, "sikayet": 2, "onceki_arama": 0},
    },
    "kiralik_eski": {
        "ad": "Bilinmeyen numara, eski hat",
        "ag": {"hat_turu": "bireysel", "hat_yasi_gun": 1100, "arama_24s": 12, "cevap_orani": 0.45, "rehberde": False, "sikayet": 0, "onceki_arama": 0},
    },
    "kurum": {
        "ad": "Kayıtlı kurum hattı",
        "ag": {"hat_turu": "kurumsal", "hat_yasi_gun": 2400, "arama_24s": 140, "cevap_orani": 0.5, "rehberde": False, "sikayet": 0, "onceki_arama": 2},
    },
    "rehber": {
        "ad": "Rehberdeki kişi",
        "ag": {"hat_turu": "bireysel", "hat_yasi_gun": 1500, "arama_24s": 4, "cevap_orani": 0.8, "rehberde": True, "sikayet": 0, "onceki_arama": 6},
    },
}


@app.get("/", include_in_schema=False)
def ana_sayfa():
    return FileResponse(STATIK / "index.html")


@app.get("/api/aramalar")
def aramalar():
    return motor.arama_listesi()


@app.get("/api/arama/{kimlik}")
def arama(kimlik: str):
    try:
        return motor.arama(kimlik)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e)) from None


@app.post("/api/puanla")
def puanla(istek: PuanlaIstegi):
    return motor.puanla([t.model_dump() for t in istek.konusma], istek.ag.model_dump())


@app.get("/api/ag-sablonlari")
def ag_sablonlari():
    return AG_SABLONLARI


@app.get("/api/basarim")
def basarim():
    return motor.basarim()


def main():
    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    motor.paket()  # model dosyası yoksa hemen hata versin
    uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
