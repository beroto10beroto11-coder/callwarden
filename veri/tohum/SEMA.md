# Tohum diyalog formatı

Tohum diyaloglar elle yazılan ana diyaloglardır. `veri/cogalt.py` bunları yer tutucuları
değiştirerek çoğaltır. Eğitim/test ayrımı **tohum kimliğine göre** yapılır, bu yüzden her tohum
kendi başına farklı bir konuşma olmalıdır (aynı diyaloğun kelime değiştirilmiş hali değil).

## Dosya

JSON Lines (`.jsonl`), UTF-8, satır başına bir diyalog.

```json
{"id": "banka_guvenlik_03", "senaryo": "banka_guvenlik", "etiket": 1, "zorluk": "orta", "son": "uyum",
 "konusma": [
   {"k": "A", "m": "Alo, iyi günler. {MAGDUR_HITAP} ile mi görüşüyorum?", "s": []},
   {"k": "B", "m": "Evet benim, buyurun."},
   {"k": "A", "m": "Ben {BANKA} güvenlik biriminden {ARAYAN_AD}. Kartınızdan az önce {TUTAR} lira çekilmeye çalışıldı.", "s": ["otorite", "korku"]}
 ]}
```

## Alanlar

| Alan | Değer |
|---|---|
| `id` | `<senaryo>_<iki haneli sıra>`, dosya içinde benzersiz |
| `senaryo` | `veri/senaryolar.py` içindeki anahtar (DOLANDIRICILIK, ZOR_NORMAL veya NORMAL) |
| `etiket` | 1 = dolandırıcılık, 0 = değil |
| `zorluk` | `kolay`, `orta`, `zor` (model için ne kadar ayırt edilmesi zor) |
| `son` | Aranan kişinin tutumu: `uyum` (ikna oluyor), `tereddut` (kararsız), `kapatti` (şüphelenip kapatıyor), `normal` (olağan bitiş) |
| `konusma` | Sıralı konuşma turları |
| `k` | `A` = arayan, `B` = aranan |
| `m` | Söylenen cümle(ler) |
| `s` | **Yalnızca A turlarında**: o turda bulunan sinyaller. Liste: `otorite`, `korku`, `aciliyet`, `gizlilik`, `talep`. Sinyal yoksa `[]` |

Sinyal etiketleri **normal aramalarda da** konur: gerçek banka "otorite" taşır, oğlunun para istemesi
"talep" ve "aciliyet" taşır. Model tek bir sinyalin dolandırıcılık demek olmadığını böyle öğrenir.

## Yer tutucular

Gerçek kişi, banka veya şirket adı yazma; bunların yerine şu yer tutucuları kullan:

| Yer tutucu | Anlamı |
|---|---|
| `{MAGDUR_HITAP}` | Arananın hitabı (ör. "Ayşe Hanım", "Mehmet Bey") |
| `{MAGDUR_AD}` | Arananın adı soyadı |
| `{ARAYAN_AD}` | Arayanın kendini tanıttığı ad soyad |
| `{YAKIN}` | Arananın yakını (ör. "oğlunuz Emre", "torununuz Elif") |
| `{YAKIN_AD}` | Yakının yalnızca adı |
| `{BANKA}` | Banka adı |
| `{KARGO}` | Kargo firması adı |
| `{OPERATOR}` | GSM operatörü adı |
| `{SIRKET}` | Diğer şirket adları (sigorta, yatırım, market vb.) |
| `{SEHIR}` | Şehir |
| `{TUTAR}` | Para tutarı (yalnızca sayı, ör. "45.000"; "lira" kelimesini sen yaz) |
| `{NUMARA}` | Dosya, sicil, takip veya kart numarası |
| `{TARIH}` | Tarih (ör. "15 Ocak") |
| `{SAAT}` | Saat (ör. "14.30") |

Kamu kurumları (savcılık, emniyet, jandarma, MASAK, SGK, e-Devlet, vergi dairesi, icra dairesi,
MHRS) adıyla yazılabilir.

## Yazım kuralları

- Telefonda konuşulan doğal Türkçe: kısa cümleler, "ııı", "şey", "bi dakka", yarım kalan cümleler,
  araya girmeler. Resmi yazı dili değil.
- 8–16 tur. Turların uzunluğu değişken olsun.
- Aranan kişiler farklı olsun: yaşlı, genç, şüpheci, saf, aceleci, sinirli.
- Aynı senaryonun tohumları farklı yollardan ilerlesin: farklı açılış, farklı bahane, farklı talep
  (para, kod, kart, altın teslimi, uygulama kurma, link), farklı son. Kalıp tekrarı olmasın.
- Dolandırıcılık tohumlarının bir kısmı `kapatti` ile bitsin (kurban şüphelenir); etiket yine 1.
- Zor normallerde dolandırıcılığı andıran unsurlar bulunsun ama gerçek kurumların davranışı
  korunsun: gerçek banka telefonda kod ya da şifre istemez, şubeye veya resmi uygulamaya yönlendirir.
- Hiçbir yapay zekâ ürün veya şirket adı yazma.
