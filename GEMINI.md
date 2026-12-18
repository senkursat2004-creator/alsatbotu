# AlSatBotu — Proje Kuralları (Antigravity)

Bu dosya `alsatbotu` deposundaki tüm sohbet ve alt ajanlar için otomatik yüklenen proje kurallarını içerir.

## Mimari ve Kritik Değişmezler
1. **Canlı Bot vs. Backtest Eşitliği:** `src/alsatbotu/trading/paper_bot.py` (`PaperTradingEngine`) ve `src/alsatbotu/backtest/engine.py` (`run_backtest`) içinde risk kuralları (`use_atr_sl_tp`, `enable_partial_tp`, `max_holding_hours`, `post_sl_side_cooldown_hours`, `trend_filter_ema200`) birebir aynı davranmalıdır. Birinde değişiklik yapıldığında diğeri ve `config/settings.yaml` mutlaka güncellenmelidir.
2. **Sıfır Gelecek Sızıntısı (Zero Lookahead):**
   - ML tahminleri her zaman **kapanmış** mumlar (`raw_df.iloc[:-1]`) üzerinden hesaplanır; canlı anlık fiyat (`raw_df.iloc[-1]["close"]`) yalnızca SL/TP/Trailing Stop ve giriş fiyatlamasında kullanılır.
   - Çoklu varlık eğitimlerinde (`scripts/train_cloud.py`) `StandardScaler` yalnızca eğitim setine fit edilir; `val`/`test` değerlendirmelerinde `predict_proba_with_context` ile varlık bazlı (`group_ids`) pencere izolasyonu korunur.
3. **Fiyat Hassasiyeti (Sub-Dollar & Mikro Coinler):**
   - Asla `round(price, 2)` veya `$price:,.2f` sabit yuvarlaması kullanma; `< 0.01` için 7, `< 1.0` için 5, `< 10.0` için 4, `>= 10.0` için 2 ondalık kullan.
4. **Windows & LightGBM Güvenliği:**
   - `.lgb.txt` modelleri Git CRLF satır sonlarından etkilenmemesi için daima UTF-8 metin okuyup `lgb.Booster(model_str=...)` ile yüklenmelidir (`.gitattributes` içinde `*.lgb.txt text eol=lf` korunmalıdır).
5. **GitHub Actions 7/24 Botu (`.github/workflows/paper_bot.yml`):**
   - Harici 15 dk `workflow_dispatch` (`:00`, `:15`, `:30`, `:45`) ile dönüşümlü olarak `:08`, `:23`, `:38`, `:53` dakikalarında `--once` ile (~7.5 dk etkin aralıkla) çalışır ve `artifacts/models/BTC_USDT_4h_ensemble_cloud` içindeki kalibre eşikleri (`metadata.json`) otomatik okur.
   - `git push` öncesi mutlaka `git pull --rebase --autostash origin main` yapılmalıdır.

## Doğrulama Komutları
- Kod veya risk değişikliği sonrası mutlaka çalıştır:
  - `pytest -q`
- Streamlit arayüz değişikliği sonrası çalıştır:
  - `python -c "from streamlit.testing.v1 import AppTest; at = AppTest.from_file('streamlit_app.py', default_timeout=30); at.run(); assert not at.exception"`
- Colab kaynak paketi güncellemek için:
  - `python scripts/package_for_colab.py`
