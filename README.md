# Nasdaq 50 + Yapay Zeka Screener

Nasdaq'ın piyasa değerine göre en büyük 50 şirketini ve 40 yapay zeka şirketini
Sharpe oranı, OOS Sharpe, permütasyon p-değeri, implied volatility (IV), kârlılık,
nakit akışı, borç ve YTD getiriyle özetleyen, Türkçe özetli bir sayfa.

**Canlı sayfa:** https://kyzelwgen.github.io/nasdaq-screener/

## Nasıl güncelleniyor?

`.github/workflows/update.yml` hafta içi her gün 20:30 UTC'de (Türkiye saatiyle 23:30) çalışır:

1. `screener/update.py` Nasdaq'tan güncel ilk 50 listesini, Yahoo Finance'ten (yfinance)
   5 yıllık günlük fiyatları, opsiyon zincirini ve yıllık finansalları çeker.
2. Metrikleri hesaplar ve `docs/index.html` + `docs/data.json` dosyalarını yazar.
3. Değişiklikleri depoya kaydeder ve GitHub Pages'e yayınlar.

Elle çalıştırmak için: **Actions → Screener'ı güncelle → Run workflow**.

Bir hissenin verisi çekilemezse önceki günün değeri kullanılır (`docs/data.json`).

## Dosyalar

- `screener/update.py`: veri çekme, metrik hesaplama, sayfa üretimi
- `screener/universe.py`: isim/sektör eşlemeleri ve yapay zeka evreni (40 şirket)
- `screener/template.html`: sayfa şablonu

## Yöntem (kısa)

- **Sharpe:** 5 yıllık günlük düzeltilmiş getiri, risksiz faiz ^IRX, ×√252
- **OOS Sharpe:** ilk %70 örneklem içi, son %30 örneklem dışı
- **Permütasyon p:** işaret çevirme testi, 5.000 tekrar, tek yönlü
- **IV:** ~42 güne en yakın vade (25–60 gün), fiyata en yakın 2 kullanım fiyatında call + put IV ortalaması
- **Finansallar:** son tamamlanan mali yıl (Yahoo Finance)

Yatırım tavsiyesi değildir.

## Yerelde çalıştırma

```bash
pip install -r requirements.txt
python screener/update.py            # veriyi çek ve docs/ altına yaz
python screener/update.py --offline  # yalnızca şablondan sayfayı yeniden üret
```
