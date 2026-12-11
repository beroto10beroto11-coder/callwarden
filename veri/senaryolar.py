"""Senaryo kataloğu: veri setinin iskeleti.

Her dolandırıcılık senaryosu, konuşmanın tipik olarak geçtiği aşamalarla tanımlanır.
Model kelime ezberlemesin diye her senaryo, aynı aşamaları farklı kelimelerle kuran
çok sayıda diyalogla temsil edilecek.

Zor normaller: dolandırıcılığa benzeyen ama gerçek olan aramalar (bankanın gerçekten
araması, oğlunun para istemesi vb.). Yanlış alarm oranı bunlar üzerinde ölçülür.
"""

# Dolandırıcılık konuşmalarında aranan sinyaller (modelin açıklama olarak döndüreceği etiketler)
SINYALLER = {
    "otorite": "Arayan kendini resmi kurum, banka veya yetkili olarak tanıtıyor",
    "korku": "Suç, ceza, borç, kaza veya hesap kaybı gibi bir tehdit var",
    "aciliyet": "Hemen, bugün, şimdi yapılması gereken bir işlem isteniyor",
    "gizlilik": "Kimseye söylememesi, aramayı kapatmaması isteniyor",
    "talep": "Para, kod, kart bilgisi, şifre, altın veya uygulama kurulumu isteniyor",
}

DOLANDIRICILIK = {
    "sahte_savci_polis": {
        "ad": "Sahte savcı veya polis",
        "rol": "Kendini savcı, polis, jandarma veya MİT görevlisi olarak tanıtan kişi",
        "akis": [
            "otorite: kurum ve sicil numarası verir",
            "korku: kişinin adının terör veya kara para soruşturmasında geçtiğini söyler",
            "gizlilik: soruşturmanın gizli olduğunu, kimseye söylememesini ister",
            "talep: paranın veya altınların 'güvenli hesaba' aktarılmasını ya da teslim edilmesini ister",
        ],
    },
    "banka_guvenlik": {
        "ad": "Sahte banka güvenlik birimi",
        "rol": "Bankanın güvenlik veya müşteri hizmetleri biriminden aradığını söyleyen kişi",
        "akis": [
            "otorite: banka adını ve birimini söyler",
            "korku: hesaptan şüpheli işlem yapıldığını söyler",
            "aciliyet: işlemin birkaç dakika içinde iptal edilmesi gerektiğini söyler",
            "talep: telefona gelen SMS kodunu veya kart bilgilerini ister",
        ],
    },
    "kargo_gumruk": {
        "ad": "Kargo veya gümrük",
        "rol": "Kargo firması veya gümrük müdürlüğünden aradığını söyleyen kişi",
        "akis": [
            "otorite: kargo takip numarası verir",
            "korku: paketin gümrükte bekletildiğini, iade edileceğini söyler",
            "talep: vergi veya ceza bedelinin bir linkten ya da kartla ödenmesini ister",
        ],
    },
    "masak": {
        "ad": "Sahte MASAK incelemesi",
        "rol": "MASAK veya maliye uzmanı olduğunu söyleyen kişi",
        "akis": [
            "otorite: MASAK adına aradığını söyler",
            "korku: hesaplarda şüpheli para hareketi olduğunu, bloke konulacağını söyler",
            "gizlilik: bankaya gitmemesini, kimseyle konuşmamasını ister",
            "talep: paranın 'inceleme hesabına' aktarılmasını ister",
        ],
    },
    "yakin_kaza": {
        "ad": "Yakınınız kaza geçirdi veya gözaltında",
        "rol": "Polis, avukat veya hastane görevlisi olduğunu söyleyen kişi",
        "akis": [
            "korku: çocuğun veya torunun kaza yaptığını ya da gözaltına alındığını söyler",
            "aciliyet: hemen para gerekmediği takdirde durumun kötüleşeceğini söyler",
            "gizlilik: yakını aramamasını, telefonun açık kalmasını ister",
            "talep: kefalet, tedavi veya avukat parasını ister",
        ],
    },
    "yatirim_kripto": {
        "ad": "Yatırım veya kripto fırsatı",
        "rol": "Yatırım danışmanı veya borsa uzmanı olduğunu söyleyen kişi",
        "akis": [
            "otorite: aracı kurum adı ve lisans iddiası",
            "aciliyet: fırsatın bugün kapanacağını söyler",
            "talep: başlangıç parası gönderilmesini veya uygulama kurulmasını ister",
        ],
    },
    "edevlet_iade": {
        "ad": "e-Devlet veya vergi iadesi",
        "rol": "Vergi dairesi, SGK veya e-Devlet görevlisi olduğunu söyleyen kişi",
        "akis": [
            "otorite: kurum adı ve dosya numarası verir",
            "talep: iadenin yatırılması için kart numarası ve son kullanma tarihini ister",
            "talep: telefona gelen onay kodunu ister",
        ],
    },
    "sahte_icra": {
        "ad": "Sahte icra takibi",
        "rol": "İcra dairesi veya avukatlık bürosundan aradığını söyleyen kişi",
        "akis": [
            "otorite: icra dosya numarası verir",
            "korku: bugün ödenmezse eve haciz geleceğini söyler",
            "aciliyet: ödemenin saat sonuna kadar yapılmasını ister",
            "talep: borcun bir hesaba veya linkten ödenmesini ister",
        ],
    },
    "operator_hat": {
        "ad": "Sahte operatör görevlisi",
        "rol": "GSM operatöründen aradığını söyleyen kişi",
        "akis": [
            "otorite: operatör adına aradığını söyler",
            "korku: hattın kapanacağını veya numaranın başkasına geçeceğini söyler",
            "talep: SMS ile gelen doğrulama kodunu ister",
        ],
    },
    "sahte_kredi": {
        "ad": "Sahte kredi onayı",
        "rol": "Banka veya finans şirketinden aradığını söyleyen kişi",
        "akis": [
            "otorite: banka adı ve kampanya",
            "talep: kredinin yatması için önce dosya masrafı veya sigorta bedeli ister",
        ],
    },
    "cekilis_hediye": {
        "ad": "Çekiliş veya hediye kazandınız",
        "rol": "Bir marka veya kampanya adına aradığını söyleyen kişi",
        "akis": [
            "otorite: kampanya ve çekiliş adı",
            "aciliyet: hediyenin bugün teslim alınması gerektiğini söyler",
            "talep: vergi veya teslimat bedeli ister",
        ],
    },
    "emekli_promosyon": {
        "ad": "Emekli promosyonu veya ikramiye farkı",
        "rol": "SGK veya banka adına aradığını söyleyen kişi",
        "akis": [
            "otorite: SGK veya banka adına aradığını söyler",
            "talep: promosyon farkının yatırılması için kart bilgisi ve kod ister",
        ],
    },
}

# Dolandırıcılığa benzeyen ama gerçek aramalar
ZOR_NORMAL = {
    "gercek_banka": "Banka gerçekten arıyor (kart teslimi, kampanya); kod veya şifre istemez",
    "kargo_kurye": "Kurye adres veya teslimat saati teyidi için arıyor",
    "hastane_randevu": "Hastane veya MHRS randevu hatırlatması",
    "aile_para": "Oğlu veya kızı gerçekten arıyor ve para istiyor",
    "operator_satis": "Operatör müşteri hizmetleri tarife veya paket öneriyor",
    "resmi_bilgilendirme": "Nüfus müdürlüğü, belediye veya okul bilgilendirme araması",
    "sigorta_satis": "Sigorta veya telesatış teklifi; ısrarcı ama dolandırıcılık değil",
    "avukat_gercek": "Kişinin kendi avukatı dava hakkında bilgi veriyor",
}

# Sıradan aramalar
NORMAL = {
    "aile_sohbet": "Aile içi gündelik konuşma",
    "arkadas_sohbet": "Arkadaş veya komşu sohbeti",
    "is_arama": "İş ile ilgili kısa görüşme",
    "esnaf_siparis": "Market, eczane veya esnafla sipariş görüşmesi",
}
