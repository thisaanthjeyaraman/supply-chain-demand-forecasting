import numpy as np
import pandas as pd

BASE_FEATURES = ['week_sin', 'week_cos', 't', 'promo', 'lag_26', 'lag_52']


def load_data(path='data/demand_data.csv'):
    df = pd.read_csv(path, parse_dates=['date'])
    return df.sort_values(['product', 'date']).reset_index(drop=True)


def add_features(df):
    df = df.sort_values(['product', 'date']).reset_index(drop=True)
    week = df['date'].dt.isocalendar().week.astype(int)
    df['week_sin'] = np.sin(2 * np.pi * week / 52)   # week number as a smooth yearly cycle
    df['week_cos'] = np.cos(2 * np.pi * week / 52)
    df['t'] = df.groupby('product').cumcount()        # 0, 1, 2, ... captures the trend
    df['lag_26'] = df.groupby('product')['demand'].shift(26)   # demand 26 weeks earlier
    df['lag_52'] = df.groupby('product')['demand'].shift(52)   # same week last year
    dummies = pd.get_dummies(df['product'], prefix='prod', dtype=int)
    return pd.concat([df, dummies], axis=1)


def get_features(df):
    return BASE_FEATURES + [c for c in df.columns if c.startswith('prod_')]


def metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    mae = np.mean(np.abs(actual - predicted))
    rmse = np.sqrt(np.mean((actual - predicted) ** 2))
    mape = np.mean(np.abs((actual - predicted) / actual)) * 100
    return mae, rmse, mape
