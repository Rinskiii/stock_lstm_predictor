"""
lstm_trading.py
===============
LSTM модель для предсказания цены закрытия акций.

Зависимости:
    pip install yfinance matplotlib torch

Использование:
    python lstm_trading.py
"""

import torch
import yfinance as yf
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

from sklearn.preprocessing import MinMaxScaler



def check_gpu() -> None:
    """
    Проверяет доступность GPU и выводит информацию об устройстве.

    Returns:
        None
    """
    print(torch.__version__)
    print(torch.cuda.is_available())
    print(torch.cuda.get_device_name(0))


def load_data(ticker: str, 
              start: str, 
              end: str
              ) -> pd.DataFrame:
    """
    Загружает исторические OHLCV данные по тикеру.

    Args:
        ticker: Тикер инструмента, например "ERAS".
        start: Дата начала в формате "YYYY-MM-DD".
        end: Дата конца в формате "YYYY-MM-DD".

    Returns:
        DataFrame с колонками Open, High, Low, Close, Volume.
    """
    df = yf.download(ticker, start=start, end=end)
    return df


def plot_close_price(df: pd.DataFrame, 
                     ticker: str
                     ) -> None:
    """
    Строит график цены закрытия.

    Args:
        df: DataFrame с историческими данными.
        ticker: Тикер инструмента для заголовка графика.

    Returns:
        None
    """
    plt.figure(figsize=(14, 5))
    plt.plot(df['Close'])
    plt.title(f'{ticker} - Close Price')
    plt.xlabel('Date')
    plt.ylabel('Price')
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def preprocess_data(df: pd.DataFrame, 
                    sequence_length: int = 60
                    ) -> tuple:
    """
    Нормализует цену закрытия и создаёт последовательности для LSTM.

    Args:
        df: DataFrame с историческими данными.
        sequence_length: Количество дней на входе модели для предсказания следующего.

    Returns:
        Кортеж (X, y, scaler) где X — входные последовательности,
        y — целевые значения, scaler — объект для обратной нормализации.
    """
    # Берём только цену закрытия
    close_prices = df['Close'].values.reshape(-1, 1)

    # Нормализуем в диапазон 0-1
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(close_prices)

    # Создаем последовательности: 60 дней -> предсказываем 61 день
    X, y = [], []
    for i in range(sequence_length, len(scaled)):
        X.append(scaled[i - sequence_length:i])
        y.append(scaled[i])

    return np.array(X), np.array(y), scaler


def split_and_convert(X: np.ndarray, y: np.ndarray, train_ratio: float = 0.8) -> tuple:
    """
    Разбивает данные на train/test и конвертирует в PyTorch тензоры.

    Args:
        X: Входные последовательности формы (samples, sequence_length, features).
        y: Целевые значения формы (samples, 1).
        train_ratio: Доля данных для обучения.

    Returns:
        Кортеж (X_train, X_test, y_train, y_test) в виде тензоров.
    """
    split = int(len(X) * train_ratio)

    X_train = torch.tensor(X[:split], dtype=torch.float32)
    X_test = torch.tensor(X[split:], dtype=torch.float32)
    y_train = torch.tensor(y[:split], dtype=torch.float32)
    y_test = torch.tensor(y[split:], dtype=torch.float32)

    return X_train, X_test, y_train, y_test


# --- Запуск ---
if __name__ == '__main__':
    check_gpu()

    ticker = 'ERAS'
    df = load_data(ticker, start='2021-07-01', end='2026-05-31')
    print(df.head())
    print(df.shape)

    plot_close_price(df, ticker)

    X, y, scaler = preprocess_data(df=df)
    print(f'X shape: {X.shape}')
    print(f'y shape: {y.shape}')

    X_train, X_test, y_train, y_test = split_and_convert(X, y)
    print(f'Train: {X_train.shape}, Test: {X_test.shape}')