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
import torch.nn as nn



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


def preprocess_data(df: pd.DataFrame, sequence_length: int = 60) -> tuple:
    """
    Нормализует признаки и создаёт последовательности для LSTM.

    Args:
        df: DataFrame с историческими данными.
        sequence_length: Количество дней на входе модели.

    Returns:
        Кортеж (X, y, scaler) где X — входные последовательности,
        y — целевые значения, scaler — объект для обратной нормализации.
    """
    # Вычисляем EMA
    df['EMA_10'] = df['Close'].ewm(span=10).mean()
    df['EMA_20'] = df['Close'].ewm(span=20).mean()
    df['EMA_50'] = df['Close'].ewm(span=50).mean()

    # Берём 4 признака: цена закрытия + три EMA
    features = df[['Close', 'EMA_10', 'EMA_20', 'EMA_50']].values

    # Нормализуем все признаки в диапазон 0-1
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(features)

    # Создаём последовательности
    X, y = [], []
    for i in range(sequence_length, len(scaled)):
        X.append(scaled[i - sequence_length:i])
        y.append(scaled[i, 0:1])

    return np.array(X), np.array(y), scaler


def split_and_convert(X: np.ndarray, 
                      y: np.ndarray, 
                      train_ratio: float = 0.8
                      ) -> tuple:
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
    y_train = torch.tensor(y[:split], dtype=torch.float32).reshape(-1, 1)
    y_test = torch.tensor(y[split:], dtype=torch.float32).reshape(-1, 1)

    return X_train, X_test, y_train, y_test


class LSTMModel(nn.Module):
    """
    LSTM модель для предсказания цены закрытия акций.

    Args:
        input_size: Количество входных признаков (1 для цены закрытия).
        hidden_size: Размер скрытого состояния LSTM.
        num_layers: Количество слоёв LSTM.
    """

    def __init__(self, 
                 input_size: int = 4, 
                 hidden_size: int = 64, 
                 num_layers: int = 2
                 ):
        
        super().__init__()

        # LSTM слой: принимает последовательность, возвращает скрытые состояния
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )

        # Полносвязный слой: превращает hidden_size в одно число (предсказание цены)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        # out содержит выходы LSTM на каждом шаге последовательности
        out, _ = self.lstm(x)

        # Берём только последний шаг последовательности — он содержит "память" обо всех 60 днях
        out = out[:, -1, :]

        # Превращаем в одно предсказанное значение
        out = self.fc(out)
        return out


def train_model(
    model: nn.Module,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    device: torch.device,
    epochs: int = 50,
    learning_rate: float = 0.001,
) -> list:
    """
    Обучает LSTM модель на тренировочных данных.

    Args:
        model: Экземпляр LSTM модели.
        X_train: Входные последовательности для обучения.
        y_train: Целевые значения для обучения.
        device: Устройство для вычислений (CPU или GPU).
        epochs: Количество эпох обучения.
        learning_rate: Скорость обучения.

    Returns:
        Список значений loss по каждой эпохе.
    """
    # Функция потерь и оптимизатор
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    # Переносим данные на GPU
    X_train = X_train.to(device)
    y_train = y_train.to(device)

    losses = []

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()

        # Прямой проход
        predictions = model(X_train)
        loss = criterion(predictions, y_train)

        # Обратный проход
        loss.backward()
        optimizer.step()

        losses.append(loss.item())

        if (epoch + 1) % 10 == 0:
            print(f'Эпоха {epoch + 1}/{epochs}, Loss: {loss.item():.6f}')

    return losses

def predict_and_plot(
    model: nn.Module,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    scaler: MinMaxScaler,
    device: torch.device,
    ticker: str,
) -> None:
    """
    Делает предсказания на тестовых данных и строит график.

    Args:
        model: Обученная LSTM модель.
        X_test: Входные последовательности для теста.
        y_test: Реальные значения для сравнения.
        scaler: Объект для обратной нормализации.
        device: Устройство для вычислений.
        ticker: Тикер инструмента для заголовка графика.

    Returns:
        None
    """
    model.eval()
    with torch.no_grad():
        X_test = X_test.to(device)
        predictions = model(X_test).cpu().numpy()

    # Создаём пустой массив из 4 колонок, вставляем предсказание в первую
    dummy = np.zeros((len(predictions), 4))
    dummy[:, 0] = predictions[:, 0]
    predictions = scaler.inverse_transform(dummy)[:, 0]

    dummy_actual = np.zeros((len(y_test), 4))
    dummy_actual[:, 0] = y_test.numpy()[:, 0]
    y_actual = scaler.inverse_transform(dummy_actual)[:, 0]

    # График
    plt.figure(figsize=(14, 5))
    plt.plot(y_actual, label='Реальная цена', color='blue')
    plt.plot(predictions, label='Предсказанная цена', color='red', linestyle='--')
    plt.title(f'{ticker} - Stock Price Prediction')
    plt.xlabel('Дни')
    plt.ylabel('Цена')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


# --- Запуск ---
if __name__ == '__main__':
    check_gpu()

    ticker: str = 'ERAS'
    df = load_data(ticker, start='2021-07-01', end='2026-05-31')
    print(df.head())
    print(df.shape)

    plot_close_price(df, ticker)

    X, y, scaler = preprocess_data(df=df)
    print(f'X shape: {X.shape}')
    print(f'y shape: {y.shape}')

    X_train, X_test, y_train, y_test = split_and_convert(X, y)
    print(f'Train: {X_train.shape}, Test: {X_test.shape}')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
          
    model = LSTMModel().to(device)
    print(model)

    losses = train_model(model, X_train, y_train, device)

    predict_and_plot(model, X_test, y_test, scaler, device, ticker)