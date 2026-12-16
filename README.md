# AlSatBotu — Kripto Finansal Tahmin & Algoritmik Alım-Satım Sistemi

Uçtan uca çalışan, modüler kripto para tahmin ve algoritmik alım-satım (algo-trading) boru hattı.

## Mimari Aşamalar

1. **Veri Toplama (`src/alsatbotu/data/`)**
   - `CCXT` (Binance vb. borsalar), Binance public REST API ve `Binance Data Vision` (`data.binance.vision`) aylık arşiv desteği.
   - Çevrimdışı testler için boğa/ayı/yatay piyasa rejimlerini içeren sentetik OHLCV üretici.
2. **Özellik Mühendisliği ve Sızıntısız Bölme (`src/alsatbotu/features/`)**
   - Ham fiyat yerine çoklu **Log Return** serileri.
   - Trend & Momentum: **EMA (9, 21, 50, 200)** göreceli mesafeleri, **RSI (14)**, **MACD**.
   - Volatilite & Hacim: **Bollinger Bantları genişliği / %B**, **ATR%**, **OBV z-score**, **Hacim MA oranı**.
   - **3 sınıflı hedef değişken** (`SELL / HOLD / BUY`) + kronolojik `%70 / %15 / %15` bölme + **yalnızca eğitim seti üzerinde fit edilen `StandardScaler`**.
3. **Model Mimarileri (`src/alsatbotu/models/`)**
   - **LightGBM** & **XGBoost** (tablosal baseline, early stopping, dengeli sınıf ağırlıkları).
   - **PyTorch LSTM** (geriye bakış penceresi `lookback_window=60`, LayerNorm + Dropout).
4. **Gerçekçi Backtest (`src/alsatbotu/backtest/`)**
   - İşlem başına komisyon (`%0.1`), kayma/slippage (`%0.05`), bar içi Stop-Loss / Take-Profit kontrolü, sabit oranlı risk pozisyon boyutlandırma (`%1.5`) ve Güven Eşiği (Confidence Threshold).
5. **Paper Trading (`src/alsatbotu/trading/`)**
   - JSON tabanlı kalıcı yerel sanal cüzdan + opsiyonel Binance Spot Testnet (`CCXT` sandbox mode) emir yönlendirme.
6. **İnteraktif Dashboard & Docker (`streamlit_app.py`, `Dockerfile`)**
   - Çok sayfalı Streamlit arayüzü (Mum grafiği, Model eğitimi, Backtest, Paper trading) ve Docker Compose kurulumu.

## Hızlı Başlangıç

### 1. CLI Boru Hattını Çalıştırın

```bash
python scripts/run_pipeline.py --symbol BTC/USDT --timeframe 1h --model lightgbm
```

Çevrimdışı / sentetik veriyle hızlı deneme:

```bash
python scripts/run_pipeline.py --source synthetic --model lightgbm
python scripts/run_pipeline.py --source synthetic --model lstm
```

### 2. Streamlit Dashboard'u Başlatın

```bash
streamlit run streamlit_app.py
```

### 3. Google Colab GPU'da Büyük Model Eğitimi (Cloud-Train, Local-Infer)

Bilgisayarınızı zorlamadan ücretsiz **Google Colab T4 / L4 / A100 GPU** üzerinde çoklu veri kaynaklı (**Binance Data Vision + Futures Funding Rate + Crypto Fear & Greed + S&P500/NASDAQ/DXY/Altın/VIX + Çapraz Kripto**) büyük **Temporal Transformer** eğitmek için:

1. [notebooks/colab_gpu_training.ipynb](notebooks/colab_gpu_training.ipynb) dosyasını Google Colab'da açın (`Runtime -> Change runtime type -> T4 GPU`).
2. Hücreleri çalıştırarak modeli GPU'da eğitin ve `.zip` paketini indirin.
3. Yerel Streamlit arayüzünde **Model eğitimi ve Colab** sayfasından `.zip` dosyasını yükleyip anında Backtest ve Paper Trading çalıştırın.

### 4. Docker ile 7/24 Çalıştırın

```bash
docker compose up --build -d
```
