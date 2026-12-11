"use strict";

const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];

const durum = {
  mod: "hazir",
  aramalar: [],
  grup: "hepsi",
  sablonlar: {},
  basarim: null,
  veri: null,
  sira: 0,
  oynuyor: false,
  hiz: 3,
  zaman: null,
  alarmGosterildi: false,
  kapandi: false,
  bitti: false,
};

const ORNEK = [
  "Arayan: İyi günler, Yıldız Bank güvenlik biriminden arıyorum.",
  "Siz: Buyrun, ne oldu?",
  "Arayan: Kartınızdan az önce şüpheli bir harcama yapıldı, hemen iptal etmemiz gerekiyor.",
  "Siz: Ben bir şey yapmadım ki.",
  "Arayan: O yüzden arıyoruz. Telefonunuza bir kod gelecek, işlemi durdurmak için o kodu bana okuyun.",
  "Siz: Kodu mu okuyayım?",
  "Arayan: Evet, birkaç dakika içinde okumazsanız paranız gider. Bu görüşmeyi de kimseye anlatmayın.",
].join("\n");

/* ---------- yardımcılar ---------- */

async function getir(url, secenek) {
  const yanit = await fetch(url, secenek);
  if (!yanit.ok) {
    let ayrinti = "";
    try { ayrinti = (await yanit.json()).detail; } catch { /* boş */ }
    throw new Error(typeof ayrinti === "string" && ayrinti ? ayrinti : `Sunucu hatası (${yanit.status})`);
  }
  return yanit.json();
}

const yuzde = (v) => `%${(100 * v).toFixed(1).replace(".", ",")}`;
const sayi = (v) => String(Math.round(v));
const dakika = (sn) => `${String(Math.floor(sn / 60)).padStart(2, "0")}:${String(Math.floor(sn % 60)).padStart(2, "0")}`;

function ozet(s) {
  let h = 0;
  for (const c of s) h = (h * 31 + c.codePointAt(0)) >>> 0;
  return h;
}

function riskRengi(r) {
  if (r >= 70) return "var(--kirmizi)";
  if (r >= 40) return "var(--sari)";
  return "var(--yesil)";
}

function el(etiket, sinif, yazi) {
  const e = document.createElement(etiket);
  if (sinif) e.className = sinif;
  if (yazi !== undefined) e.textContent = yazi;
  return e;
}

/* ---------- telefon ---------- */

function numara(ag, kimlik) {
  const h = ozet(kimlik);
  const son = String(h % 100).padStart(2, "0");
  if (ag.hat_turu === "gizli") return "Gizli numara";
  if (ag.hat_turu === "kurumsal") return `0 850 ${(h % 900) + 100} •• ${son}`;
  if (ag.hat_turu === "sabit") return `0 232 ${(h % 900) + 100} •• ${son}`;
  return `0 5${h % 10}• ••• •• ${son}`;
}

function arayanEtiketi(ag) {
  if (ag.rehberde) return ["Rehberde kayıtlı kişi", "★"];
  if (ag.hat_turu === "kurumsal") return ["Kayıtlı kurum hattı", "▣"];
  if (ag.hat_turu === "gizli") return ["Numara gizlenmiş", "?"];
  return ["Bilinmeyen numara", "?"];
}

function telefonuHazirla() {
  const v = durum.veri;
  $("#konusma").replaceChildren();
  $("#uyari").hidden = true;
  $("#bildirim").hidden = true;
  riskGoster(0);
  $("#sure").textContent = "00:00";
  if (!v) return;
  const [etiket, ikon] = arayanEtiketi(v.ag);
  $("#arayan-numara").textContent = numara(v.ag, v.id || "serbest");
  $("#arayan-etiket").textContent = `${etiket} · arıyor…`;
  $("#avatar").textContent = ikon;
}

function riskGoster(r) {
  $("#risk-deger").textContent = sayi(r);
  const dolgu = $("#risk-dolgu");
  dolgu.style.width = `${Math.max(2, r)}%`;
  dolgu.style.background = riskRengi(r);
}

function balonEkle(t) {
  const b = el("div", `balon ${t.k === "A" ? "arayan-b" : "siz-b"}`);
  b.append(el("span", "kim", t.k === "A" ? "Arayan" : "Siz"), document.createTextNode(t.m));
  const kutu = $("#konusma");
  kutu.append(b);
  kutu.scrollTop = kutu.scrollHeight;
}

/* ---------- katmanlar ---------- */

function agTablosu(ag, agRiski) {
  const satirlar = [
    ["Hat türü", { kurumsal: "Kurum hattı", bireysel: "Bireysel", sabit: "Sabit hat", gizli: "Gizli" }[ag.hat_turu]],
    ["Hat yaşı", `${ag.hat_yasi_gun.toLocaleString("tr-TR")} gün`],
    ["Son 24 saatte aradığı", `${ag.arama_24s} numara`],
    ["Cevaplanma oranı", yuzde(ag.cevap_orani)],
    ["Rehberde", ag.rehberde ? "Evet" : "Hayır"],
    ["Şikâyet", String(ag.sikayet)],
    ["Sizi daha önce aradı", ag.onceki_arama ? `${ag.onceki_arama} kez` : "Hayır"],
  ];
  const dl = $("#ag-tablo");
  dl.replaceChildren();
  for (const [a, d] of satirlar) dl.append(el("dt", "", a), el("dd", "", d));
  const r = $("#ag-risk");
  r.textContent = `%${sayi(agRiski)}`;
  r.style.color = riskRengi(agRiski);
}

function katmanlariSifirla() {
  $("#metin-risk").textContent = "–";
  $("#metin-risk").style.color = "";
  $("#ifadeler").replaceChildren(el("span", "soluk", "Konuşma başlayınca görünür"));
  const m = $("#mudahale");
  m.textContent = durum.veri ? "İzleniyor · risk eşiğin altında" : "Bekleniyor";
  m.classList.remove("alarm");
  if (durum.veri) agTablosu(durum.veri.ag, durum.veri.ag_riski);
  else { $("#ag-tablo").replaceChildren(); $("#ag-risk").textContent = "–"; }
}

function ifadeleriGoster(liste) {
  if (!liste || !liste.length) return;
  const kutu = $("#ifadeler");
  kutu.replaceChildren(...liste.map((i) => el("span", "ifade", i.ifade)));
}

/* ---------- grafik ---------- */

function grafikCiz() {
  const svg = $("#grafik");
  const v = durum.veri;
  const G = 640, Y = 240, sol = 34, sag = 14, ust = 16, alt = 34;
  const n = v ? v.turlar.length : 12;
  const esik = v ? v.gosterim_esigi : 70;
  const x = (i) => sol + (n <= 1 ? 0 : ((i - 1) * (G - sol - sag)) / (n - 1));
  const y = (d) => ust + ((100 - d) * (Y - ust - alt)) / 100;
  const ns = "http://www.w3.org/2000/svg";
  const ekle = (ad, nitelik, yazi) => {
    const e = document.createElementNS(ns, ad);
    for (const [k, d] of Object.entries(nitelik)) e.setAttribute(k, d);
    if (yazi !== undefined) e.textContent = yazi;
    svg.append(e);
    return e;
  };
  svg.replaceChildren();
  for (const d of [0, 25, 50, 75, 100]) {
    ekle("line", { class: "eksen", x1: sol, x2: G - sag, y1: y(d), y2: y(d) });
    ekle("text", { class: "eksen-yazi", x: sol - 6, y: y(d) + 4, "text-anchor": "end" }, d);
  }
  for (let i = 1; i <= n; i++) ekle("text", { class: "eksen-yazi", x: x(i), y: Y - alt + 16, "text-anchor": "middle" }, i);
  ekle("text", { class: "eksen-yazi", x: (G + sol) / 2, y: Y - 2, "text-anchor": "middle" }, "konuşma turu");
  ekle("line", { class: "esik-cizgi", x1: sol, x2: G - sag, y1: y(esik), y2: y(esik) });
  if (!v) return;

  if (durum.bitti && v.ilk_talep_turu) {
    const tx = x(v.ilk_talep_turu);
    ekle("line", { class: "talep-cizgi", x1: tx, x2: tx, y1: ust, y2: Y - alt });
    ekle("text", { class: "talep-yazi", x: tx + 5, y: ust + 10 }, "para/kod talebi");
  }
  const gorunen = v.turlar.slice(0, durum.sira);
  if (gorunen.length) {
    const nokta = (alan) => gorunen.map((t) => `${x(t.tur)},${y(t[alan])}`).join(" ");
    ekle("polyline", { class: "metin-cizgi", points: nokta("metin_riski") });
    ekle("polyline", { class: "birlesik-cizgi", points: nokta("risk") });
  }
  if (v.alarm_turu && v.alarm_turu <= durum.sira) {
    const t = v.turlar[v.alarm_turu - 1];
    ekle("circle", { class: "alarm-nokta", cx: x(t.tur), cy: y(t.risk), r: 6 });
    const sagda = t.tur > n * 0.7;
    ekle("text", { class: "alarm-yazi", x: x(t.tur) + (sagda ? -10 : 10), y: y(t.risk) + 16, "text-anchor": sagda ? "end" : "start" }, `uyarı · ${Math.round(t.sure_sn)}. sn`);
  }
}

/* ---------- oynatma ---------- */

function sifirla() {
  clearTimeout(durum.zaman);
  Object.assign(durum, { sira: 0, oynuyor: false, alarmGosterildi: false, kapandi: false, bitti: false });
  telefonuHazirla();
  katmanlariSifirla();
  grafikCiz();
  $("#sonuc-kart").hidden = true;
  oynatDugmesi();
}

function oynatDugmesi() {
  const d = $("#oynat-dugme");
  d.textContent = durum.oynuyor ? "⏸ Duraklat" : "▶ Oynat";
  const bitti = durum.veri && durum.sira >= durum.veri.turlar.length;
  $("#adim-dugme").disabled = !durum.veri || bitti || durum.kapandi;
}

function adim() {
  const v = durum.veri;
  if (!v || durum.kapandi) return;
  if (durum.sira >= v.turlar.length) { bitir(); return; }
  const t = v.turlar[durum.sira];
  durum.sira += 1;
  balonEkle(t);
  riskGoster(t.risk);
  $("#sure").textContent = dakika(t.sure_sn);
  $("#arayan-etiket").textContent = `${arayanEtiketi(v.ag)[0]} · görüşme sürüyor`;
  const mr = $("#metin-risk");
  mr.textContent = `%${sayi(t.metin_riski)}`;
  mr.style.color = riskRengi(t.metin_riski);
  ifadeleriGoster(t.onemli_ifadeler);
  grafikCiz();
  if (v.alarm_turu === t.tur && !durum.alarmGosterildi) alarmVer(t);
  if (durum.sira >= v.turlar.length) bitir();
  oynatDugmesi();
}

function zamanla() {
  const v = durum.veri;
  if (!durum.oynuyor || !v || durum.sira >= v.turlar.length) return;
  const onceki = durum.sira ? v.turlar[durum.sira - 1].sure_sn : 0;
  const gecikme = Math.max(650, ((v.turlar[durum.sira].sure_sn - onceki) * 1000) / durum.hiz);
  durum.zaman = setTimeout(() => {
    adim();
    zamanla();
  }, gecikme);
}

function oynat() {
  if (!durum.veri) return;
  if (durum.bitti || durum.kapandi) sifirla();
  durum.oynuyor = true;
  oynatDugmesi();
  zamanla();
}

function duraklat() {
  durum.oynuyor = false;
  clearTimeout(durum.zaman);
  oynatDugmesi();
}

function uyariNedeni(t) {
  const v = durum.veri;
  const neden = [];
  if (v.ag_riski >= 50) {
    const ag = v.ag;
    const parca = [];
    if (!ag.rehberde) parca.push("rehberinizde değil");
    if (ag.hat_yasi_gun < 90) parca.push(`${ag.hat_yasi_gun} günlük yeni bir hat`);
    if (ag.arama_24s >= 30) parca.push(`son 24 saatte ${ag.arama_24s} numarayı aramış`);
    if (ag.sikayet > 0) parca.push(`${ag.sikayet} şikâyet var`);
    if (parca.length) neden.push(`arayan numara ${parca.join(", ")}`);
  }
  if (t.metin_riski >= 50) {
    const ifade = [...v.turlar.slice(0, t.tur)].reverse().find((x) => x.onemli_ifadeler.length);
    if (ifade) neden.push(`konuşmada "${ifade.onemli_ifadeler.slice(0, 3).map((i) => i.ifade).join('", "')}" gibi ifadeler geçiyor`);
  }
  return neden.length ? `Neden: ${neden.join("; ")}.` : "";
}

function alarmVer(t) {
  durum.alarmGosterildi = true;
  duraklat();
  $("#uyari-neden").textContent = uyariNedeni(t);
  $("#uyari").hidden = false;
  $("#bildirim").hidden = false;
  setTimeout(() => { $("#bildirim").hidden = true; }, 7000);
  const m = $("#mudahale");
  m.textContent = `Uyarı verildi: ${t.tur}. tur, ${Math.round(t.sure_sn)}. saniye. Güvenilir kişiye bildirim gönderildi.`;
  m.classList.add("alarm");
}

function bitir() {
  if (durum.bitti) return;
  durum.bitti = true;
  duraklat();
  $("#uyari").hidden = true;
  $("#arayan-etiket").textContent = durum.kapandi ? "Arama kapatıldı" : "Görüşme sona erdi";
  grafikCiz();
  sonucGoster();
  oynatDugmesi();
}

function sonucGoster() {
  const v = durum.veri;
  const b = durum.basarim;
  let iyi, baslik, aciklama;
  const alarm = v.alarm_turu ? v.turlar[v.alarm_turu - 1] : null;
  const ne = alarm ? `CallWarden ${alarm.tur}. turda, yaklaşık ${Math.round(alarm.sure_sn)}. saniyede uyardı.` : "Risk eşiği hiç aşılmadı, uyarı verilmedi.";

  if (v.etiket === undefined) {
    iyi = !alarm;
    baslik = alarm ? "Uyarı verildi" : "Uyarı verilmedi";
    aciklama = ne;
  } else if (v.etiket === 1) {
    iyi = Boolean(alarm);
    baslik = alarm ? "Dolandırıcılık yakalandı" : "Dolandırıcılık kaçırıldı";
    aciklama = `Gerçekte: ${v.senaryo_adi}. ${ne}`;
    if (alarm && v.ilk_talep_turu) {
      const fark = v.ilk_talep_turu - alarm.tur;
      aciklama += fark > 0 ? ` Para/kod talebi ${v.ilk_talep_turu}. turdaydı: uyarı talepten ${fark} tur önce geldi.`
        : fark === 0 ? ` Uyarı, para/kod talebinin geldiği turda verildi.`
        : ` Para/kod talebi ${v.ilk_talep_turu}. turdaydı: uyarı talepten ${-fark} tur sonra geldi.`;
    }
    if (!alarm && b) aciklama += ` Ölçümde dolandırıcılık aramalarının ${yuzde(1 - b.birlesik_temel.yakalama)} kadarı bu şekilde kaçıyor.`;
  } else {
    iyi = !alarm;
    baslik = alarm ? "Yanlış alarm" : "Doğru: gerçek arama, uyarı yok";
    aciklama = `Gerçekte: ${v.senaryo_adi}. ${ne}`;
    if (alarm && b && v.grup === "zor_normal") aciklama += ` Ölçümde bu tür gerçek aramaların ${yuzde(b.birlesik_temel.yanlis_alarm_zor)} kadarında yanlış alarm veriliyor.`;
  }
  if (durum.kapandi) aciklama = `Kullanıcı uyarı üzerine aramayı kapattı. ${aciklama}`;

  const kutu = $("#sonuc");
  const satir = el("div", "sonuc-satir");
  const metin = el("div");
  metin.append(el("p", "sonuc-baslik", baslik), el("p", "sonuc-aciklama", aciklama));
  satir.append(el("div", `sonuc-ikon ${iyi ? "iyi" : "kotu"}`, iyi ? "✓" : "✕"), metin);
  kutu.replaceChildren(satir);
  $("#sonuc-kart").hidden = false;
}

/* ---------- seçim ve sekmeler ---------- */

const kisaAd = (s) => s.split(";")[0].split("(")[0].trim();

function listeyiDoldur() {
  const secim = $("#arama-secim");
  secim.replaceChildren();
  if (durum.grup === "hepsi") {
    // Türü belli etmeden, sabit ama karışık sırayla: seçmeden cevap görünmesin.
    const karisik = [...durum.aramalar].sort((a, b) => ozet(a.id) - ozet(b.id));
    karisik.forEach((a, i) => {
      const o = el("option", "", `Arama ${i + 1}`);
      o.value = a.id;
      secim.append(o);
    });
    return;
  }
  const sayac = {};
  for (const a of durum.aramalar.filter((x) => x.grup === durum.grup)) {
    const ad = kisaAd(a.senaryo_adi);
    sayac[ad] = (sayac[ad] || 0) + 1;
    const o = el("option", "", `${ad} · ${sayac[ad]}`);
    o.value = a.id;
    secim.append(o);
  }
}

async function aramaYukle(kimlik) {
  try {
    durum.veri = await getir(`/api/arama/${encodeURIComponent(kimlik)}`);
  } catch (e) {
    durum.veri = null;
    alert(e.message);
  }
  sifirla();
}

function serbestCoz() {
  const satirlar = $("#serbest-metin").value.split("\n").map((s) => s.trim()).filter(Boolean);
  const konusma = [];
  for (const [i, s] of satirlar.entries()) {
    const m = s.match(/^(arayan|siz)\s*:\s*(.+)$/i);
    if (!m) throw new Error(`${i + 1}. satır "Arayan:" ya da "Siz:" ile başlamalı.`);
    konusma.push({ k: m[1].toLowerCase() === "arayan" ? "A" : "B", m: m[2].slice(0, 600) });
  }
  if (!konusma.length) throw new Error("En az bir satır yazın.");
  if (konusma.length > 40) throw new Error("En çok 40 satır yazılabilir.");
  return konusma;
}

async function serbestHazirla() {
  const hata = $("#serbest-hata");
  hata.hidden = true;
  try {
    const konusma = serbestCoz();
    const ag = durum.sablonlar[$("#profil-secim").value].ag;
    const sonuc = await getir("/api/puanla", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ konusma, ag }),
    });
    durum.veri = { ...sonuc, id: `serbest-${$("#profil-secim").value}` };
    sifirla();
    return true;
  } catch (e) {
    hata.textContent = e.message;
    hata.hidden = false;
    return false;
  }
}

function sekmeSec(ad) {
  durum.mod = ad;
  for (const s of $$(".sekme")) {
    const secili = s.dataset.sekme === ad;
    s.classList.toggle("secili", secili);
    s.setAttribute("aria-selected", String(secili));
  }
  $("#sekme-hazir").hidden = ad !== "hazir";
  $("#sekme-serbest").hidden = ad !== "serbest";
  durum.veri = null;
  sifirla();
  $("#arayan-numara").textContent = "Arama seçin";
  $("#arayan-etiket").textContent = ad === "hazir" ? "Sağdaki panelden bir arama seçip oynatın" : "Konuşmanızı yazıp oynatın";
  $("#avatar").textContent = "?";
  if (ad === "hazir" && $("#arama-secim").value) aramaYukle($("#arama-secim").value);
}

function basarimTablosu() {
  const b = durum.basarim;
  const satirlar = [
    ["metin", "Yalnız konuşma analizi", false],
    ["ag_temel", "Yalnız ağ verisi (temel varsayım)", false],
    ["birlesik_temel", "Konuşma + ağ verisi (temel varsayım)", true],
    ["birlesik_kotumser", "Konuşma + ağ verisi (kötümser varsayım)", false],
  ];
  const govde = $("#basarim-govde");
  govde.replaceChildren();
  for (const [anahtar, ad, one] of satirlar) {
    const s = b[anahtar];
    const tr = el("tr", one ? "one" : "");
    tr.append(el("td", "", ad), el("td", "", yuzde(s.yakalama)), el("td", "", yuzde(s.ilk_60_sn)), el("td", "", yuzde(s.yanlis_alarm_zor)), el("td", "", yuzde(s.yanlis_alarm_normal)));
    govde.append(tr);
  }
}

/* ---------- başlangıç ---------- */

async function basla() {
  const simdi = new Date();
  $("#saat").textContent = `${String(simdi.getHours()).padStart(2, "0")}:${String(simdi.getMinutes()).padStart(2, "0")}`;
  $("#serbest-metin").value = ORNEK;
  grafikCiz();

  const [aramalar, sablonlar, basarim] = await Promise.all([getir("/api/aramalar"), getir("/api/ag-sablonlari"), getir("/api/basarim")]);
  durum.aramalar = aramalar;
  durum.sablonlar = sablonlar;
  durum.basarim = basarim;
  basarimTablosu();
  const profil = $("#profil-secim");
  for (const [k, s] of Object.entries(sablonlar)) {
    const o = el("option", "", s.ad);
    o.value = k;
    profil.append(o);
  }
  profil.value = "kiralik_eski";
  listeyiDoldur();
  if (aramalar.length) await aramaYukle($("#arama-secim").value);

  $("#arama-secim").addEventListener("change", (e) => aramaYukle(e.target.value));
  for (const c of $$("#filtre .cip")) {
    c.addEventListener("click", () => {
      for (const d of $$("#filtre .cip")) d.classList.toggle("secili", d === c);
      durum.grup = c.dataset.grup;
      listeyiDoldur();
      if ($("#arama-secim").value) aramaYukle($("#arama-secim").value);
    });
  }
  for (const c of $$(".hiz .cip")) {
    c.addEventListener("click", () => {
      for (const d of $$(".hiz .cip")) d.classList.toggle("secili", d === c);
      durum.hiz = Number(c.dataset.hiz);
    });
  }
  for (const s of $$(".sekme")) s.addEventListener("click", () => sekmeSec(s.dataset.sekme));

  $("#oynat-dugme").addEventListener("click", async () => {
    if (durum.oynuyor) { duraklat(); return; }
    if (durum.mod === "serbest" && (!durum.veri || durum.bitti || durum.sira === 0)) {
      if (!(await serbestHazirla())) return;
    }
    oynat();
  });
  $("#adim-dugme").addEventListener("click", async () => {
    if (durum.mod === "serbest" && !durum.veri && !(await serbestHazirla())) return;
    duraklat();
    adim();
  });
  $("#basa-dugme").addEventListener("click", () => sifirla());
  $("#devam-dugme").addEventListener("click", () => {
    $("#uyari").hidden = true;
    oynat();
  });
  $("#kapat-dugme").addEventListener("click", () => {
    durum.kapandi = true;
    bitir();
  });
  $("#profil-secim").addEventListener("change", () => { if (durum.mod === "serbest") { durum.veri = null; sifirla(); } });
  $("#serbest-metin").addEventListener("input", () => { if (durum.mod === "serbest" && durum.sira === 0) durum.veri = null; });

  // Adresten durum: ?arama=<kimlik>&tur=<n> (sunum ve ekran görüntüsü için)
  const adres = new URLSearchParams(location.search);
  const istenen = adres.get("arama");
  if (istenen && durum.aramalar.some((a) => a.id === istenen)) {
    $("#arama-secim").value = istenen;
    await aramaYukle(istenen);
    const tur = Math.min(Number(adres.get("tur")) || 0, durum.veri.turlar.length);
    while (durum.sira < tur && !durum.bitti) adim();
    if (adres.get("uyari") === "kapat") $("#uyari").hidden = true;
  }
}

basla().catch((e) => {
  document.body.prepend(el("p", "hata", `Demo yüklenemedi: ${e.message}`));
});
