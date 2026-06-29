# stock-lstm-predictor

LSTM модель для предсказания цены закрытия акций на PyTorch.

## Стек

- Python 3.11
- PyTorch 2.10 (CUDA 12.8, RTX 5060)
- yfinance, pandas, numpy, matplotlib, scikit-learn

## Структура

```
stock-lstm-predictor/
├── lstm_trading.py      # основной скрипт
├── environment.yml      # conda окружение
├── .gitignore
└── README.md
```

## Запуск

```bash
conda activate pytorch_blackwell_env
python lstm_trading.py
```

## Прогресс

- [x] Шаг 1 — загрузка данных (yfinance)
- [x] Шаг 2 — визуализация цены закрытия
- [x] Шаг 3 — препроцессинг (MinMaxScaler, sequences)
- [x] Шаг 4 — train/test split, конвертация в тензоры
- [ ] Шаг 5 — архитектура LSTM
- [ ] Шаг 6 — обучение на GPU
- [ ] Шаг 7 — предикшены и визуализация