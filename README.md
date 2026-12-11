# CallWarden

**Telefon dolandırıcılığına karşı konuşma anında uyarı sistemi**

CallWarden, gelen bir telefon aramasının dolandırıcılık olup olmadığını konuşma bitmeden tespit eder ve kullanıcıyı para göndermeden önce uyarır.

## Üç katman

1. **Ağ sinyali:** Arayan hattın davranışından (hat yaşı, arama yoğunluğu, görüşme süreleri) konuşma içeriğine bakmadan bir ön risk skoru üretir.
2. **Cihaz içi konuşma analizi:** Kullanıcının onayıyla, telefonun içinde çalışan Türkçe model konuşmanın gidişatını izler: otorite iddiası, aciliyet, gizlilik isteği, para veya kod talebi. Ses ve metin cihazdan çıkmaz.
3. **Müdahale:** Risk eşiği aşılınca kullanıcıya uyarı verir ve seçtiği güvenilir yakına bildirim gönderir.

## Demo

Solda telefon ekranı (gelen arama, canlı konuşma, uyarı), sağda üç katmanın tur tur analizi. Hazır aramaların hiçbiri modelin eğitiminde kullanılmadı; "Kendin dene" sekmesinde kendi konuşmanızı yazabilirsiniz.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m veri.cogalt --kopya 10 --tohum 42      # 2880 konuşma
.venv/bin/python -m model.birlesik --yalniz-demo           # demo modeli (~2 dk)
.venv/bin/python -m demo.sunucu                            # http://127.0.0.1:8000
```

## Sonuçlar

6 katlı gruplu çapraz doğrulama: bir ana diyaloğun bütün kopyaları aynı katta; eşik ve ayarlar iç çapraz doğrulamayla, test katı hiç görülmeden seçilir. Güven aralıkları ana diyaloğa göre kümeli bootstrap ile.

| Sistem | Yakalama | İlk 60 sn | Yanlış alarm (zor normal) | Yanlış alarm (sıradan) |
|---|---|---|---|---|
| Yalnız konuşma analizi | %77,9 [71,2 – 84,1] | %74,9 | %5,4 [1,9 – 10,1] | %0,0 |
| Yalnız ağ verisi (temel varsayım) | %70,6 | %70,6 | %3,0 | %0,4 |
| **Konuşma + ağ verisi (temel varsayım)** | **%95,3** [93,6 – 96,8] | **%94,8** | **%3,5** [1,8 – 5,7] | %0,2 |
| Konuşma + ağ verisi (kötümser varsayım) | %88,5 [85,0 – 91,5] | %87,2 | %4,4 [1,9 – 7,5] | %0,2 |

"Zor normal": dolandırıcılığa benzeyen gerçek aramalar (bankanın gerçekten araması, kurye, yakının para istemesi, telesatış…).

**Sınırlılıklar.** Konuşmalar gerçek aramalardan değil, yazılmış 288 ana diyalogdan çoğaltıldı. Ağ verisi gerçek operatör verisi değil, varsayımlara dayalı benzetimdir (`veri/ag.py`); katkısı bu yüzden iki varsayım setiyle ölçüldü. Diyaloglardaki banka, operatör ve kişi adları uydurmadır. Gerçek başarım, gerçek arama verisiyle yapılacak bir pilotta ölçülmelidir.

Karşılaştırılan diğer modeller (Türkçe ön eğitimli dil modeli, ince ayarlı ve donmuş) bu veri boyutunda taban modelin gerisinde kaldı; ayrıntılar `sonuclar/` klasöründe.

## Klasörler

- `veri/`: senaryo kataloğu, tohum diyaloglar, çoğaltma, ağ verisi benzetimi
- `model/`: taban model, dil modeli deneyleri, birleşik sistem, ortak değerlendirme
- `demo/`: FastAPI sunucusu ve web arayüzü
- `sonuclar/`: ölçüm sonuçları (JSON)
