import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm
from sklearn.ensemble import RandomForestRegressor
from common import load_data, add_features, get_features

FUTURE_WEEKS = 12      # keep at 26 or less (the model uses 26-week lags)
SERVICE_LEVEL = 0.95   # 95% chance of not running out during a lead time
LEAD_TIME_WEEKS = {'Water Bottle': 2, 'Winter Jacket': 4, 'Notebook': 3}  # supplier delivery time

os.makedirs('outputs', exist_ok=True)
history = load_data()
last_date = history['date'].max()

# 1. Add empty rows for the future weeks (demand unknown, no promotions planned)
future_rows = [
    {'date': last_date + pd.Timedelta(weeks=k), 'product': p, 'demand': np.nan, 'promo': 0}
    for p in history['product'].unique()
    for k in range(1, FUTURE_WEEKS + 1)
]
combined = add_features(pd.concat([history, pd.DataFrame(future_rows)], ignore_index=True))
FEATURES = get_features(combined)

# 2. Train on all known history, then predict the future rows
known = combined[combined['demand'].notna()].dropna(subset=['lag_26', 'lag_52'])
future = combined[combined['demand'].isna()].copy()
model = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=42, n_jobs=-1)
model.fit(known[FEATURES], known['demand'])
future['forecast'] = model.predict(future[FEATURES]).round()
future[['date', 'product', 'forecast']].to_csv('outputs/forecast.csv', index=False)

# 3. Typical weekly forecast error per product (from the Step 3 exam)
errors = pd.read_csv('outputs/model_results_by_product.csv')
rmse = errors[errors['model'] == 'random_forest'].set_index('product')['RMSE']

# 4. Safety stock and reorder point
z = norm.ppf(SERVICE_LEVEL)   # 1.645 for 95%
rows = []
for product, g in future.sort_values('date').groupby('product'):
    L = LEAD_TIME_WEEKS[product]
    lead_time_demand = g['forecast'].iloc[:L].sum()
    safety_stock = z * rmse[product] * np.sqrt(L)
    rows.append({
        'product': product,
        'lead_time_weeks': L,
        'forecast_total': int(g['forecast'].sum()),
        'lead_time_demand': int(lead_time_demand),
        'safety_stock': int(round(safety_stock)),
        'reorder_point': int(round(lead_time_demand + safety_stock)),
    })
plan = pd.DataFrame(rows)
plan.to_csv('outputs/inventory_plan.csv', index=False)
print(plan.to_string(index=False))

# 5. Chart: last 52 weeks of history plus the forecast
products = sorted(history['product'].unique())
fig, axes = plt.subplots(len(products), 1, figsize=(11, 4 * len(products)), squeeze=False)
for ax, product in zip(axes.flatten(), products):
    h = history[history['product'] == product].tail(52)
    f = future[future['product'] == product]
    ax.plot(h['date'], h['demand'], label='History')
    ax.plot(f['date'], f['forecast'], 'r--o', label='Forecast')
    ax.set_title(product)
    ax.legend()
plt.tight_layout()
plt.savefig('outputs/04_forecast.png', dpi=150)
plt.close()
print('Saved outputs/04_forecast.png')
