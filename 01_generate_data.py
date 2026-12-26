import os
import numpy as np
import pandas as pd

np.random.seed(42)  # makes results repeatable
os.makedirs('data', exist_ok=True)

# 4 years of weekly data = 208 weeks
dates = pd.date_range('2021-01-04', periods=208, freq='W-MON')

# name: (base weekly demand, yearly growth, seasonality strength, peak week of year)
products = {
    'Water Bottle': (500, 0.08, 0.30, 28),   # peaks in summer
    'Winter Jacket': (300, 0.05, 0.60, 50),  # peaks in winter
    'Notebook': (800, 0.03, 0.25, 36),       # peaks at back-to-school
}

rows = []
for product, (base, growth, season, peak_week) in products.items():
    for i, date in enumerate(dates):
        week = date.isocalendar()[1]
        trend = base * (1 + growth) ** (i / 52)
        seasonal = 1 + season * np.cos(2 * np.pi * (week - peak_week) / 52)
        promo = 1 if np.random.rand() < 0.12 else 0   # about 12% of weeks have a promotion
        promo_lift = 1.25 if promo else 1.0
        noise = np.random.normal(1, 0.07)
        demand = max(0, round(trend * seasonal * promo_lift * noise))
        rows.append([date, product, demand, promo])

df = pd.DataFrame(rows, columns=['date', 'product', 'demand', 'promo'])
df.to_csv('data/demand_data.csv', index=False)
print('Saved data/demand_data.csv')
print(df.head())
print('Rows:', len(df))
