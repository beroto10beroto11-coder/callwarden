# CallWarden

**Telefon dolandırıcılığına karşı konuşma anında uyarı sistemi**

CallWarden, gelen bir telefon aramasının dolandırıcılık olup olmadığını konuşma bitmeden tespit eder ve kullanıcıyı para göndermeden önce uyarır.

## Üç katman

1. **Ağ sinyali:** Arayan hattın davranışından (hat yaşı, arama yoğunluğu, görüşme süreleri) konuşma içeriğine bakmadan bir ön risk skoru üretir.
2. **Cihaz içi konuşma analizi:** Kullanıcının onayıyla, telefonun içinde çalışan Türkçe model konuşmanın gidişatını izler: otorite iddiası, aciliyet, gizlilik isteği, para veya kod talebi. Ses ve metin cihazdan çıkmaz.
3. **Müdahale:** Risk eşiği aşılınca kullanıcıya uyarı verir ve seçtiği güvenilir yakına bildirim gönderir.

## Durum

Geliştirme aşamasında. Bu depo, Turkcell "Yarının Teknoloji Liderleri" 2026-2027 yarışması için hazırlanan web demosunu içerecek.
