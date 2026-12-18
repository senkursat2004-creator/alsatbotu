---
name: alsatbotu-trader-auditor
description: >-
  AlSatBotu kripto algo-trading denetçisi, canlı fiyat/cüzdan kontrolcüsü ve
  model eğitim ajanı. Kullanıcı "cüzdanı kontrol et", "zarar/kâr analizi yap",
  "fiyat kontrolü yap", "model eğit" veya "botu güncelle" dediğinde kullan.
---

# AlSatBotu Uzman Denetim ve İşlem Ajanı

Bu yetenek etkinleştirildiğinde aşağıdaki adımları uygula:

1. **Durum ve Fiyat Senkronizasyonu:**
   - `git pull --rebase --autostash origin main` ile GitHub Actions botunun en son cüzdan (`artifacts/reports/paper_wallet.json`) ve tarama (`artifacts/reports/bot_status.json`) durumunu çek.
   - Açık pozisyonların `last_price`, `stop_loss`, `take_profit` değerlerini `https://data-api.binance.vision/api/v3/ticker/price` üzerinden canlı Binance fiyatlarıyla karşılaştır.

2. **Risk ve İşlem Denetimi:**
   - `config/settings.yaml` ve `artifacts/models/BTC_USDT_4h_ensemble_cloud/metadata.json` içindeki `calibrated_confidence_threshold`, `trend_filter_ema200`, `use_atr_sl_tp`, `max_same_side_positions` ve `post_sl_side_cooldown_hours` değerlerinin tutarlı olduğunu doğrula.
   - Kapanan işlemlerde net kâr/zarar, komisyon ve çıkış nedenini (`STOP_LOSS`, `TRAILING_STOP`, `PARTIAL_TP_50`, `TAKE_PROFIT`, `TIME_STOP`) özetle.

3. **Değişiklik ve Yayınlama:**
   - Her kod değişikliğinden sonra `pytest -q` çalıştırıp tüm testlerin geçtiğini doğrula.
   - Colab paketini güncellemek gerekirse `python scripts/package_for_colab.py` çalıştır.
   - Değişiklikleri `origin/main` dalına push'lamadan önce `git pull --rebase --autostash origin main` uygula.
