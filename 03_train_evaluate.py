import os
import warnings
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from common import load_data, add_features, get_features, metrics

warnings.filterwarnings('ignore')
os.makedirs('outputs', exist_ok=True)

HORIZON = 26  # weeks hidden from the models and used as the exam

df = add_features(load_data())
FEATURES = get_features(df)

all_dates = sorted(df['date'].unique())
cutoff = all_dates[-HORIZON]            # first week of the exam period
train = df[df['date'] < cutoff]
test = df[df['date'] >= cutoff].copy()

# Model 4: Random Forest (one model shared by all products)
train_rf = train.dropna(subset=['lag_26', 'lag_52'])   # first 52 weeks have no lag_52
rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=42, n_jobs=-1)
rf.fit(train_rf[FEATURES], train_rf['demand'])
test['pred_random_forest'] = rf.predict(test[FEATURES])

MODELS = ['naive', 'seasonal_naive', 'holt_winters', 'random_forest']
results, parts = [], []

for product, te in test.groupby('product'):
    te = te.copy()
    y_train = train.loc[train['product'] == product, 'demand'].values
    te['pred_naive'] = y_train[-1]                 # Model 1: repeat last value
    te['pred_seasonal_naive'] = te['lag_52']       # Model 2: same week last year
    hw = ExponentialSmoothing(y_train, trend='add', seasonal='add', seasonal_periods=52).fit()
    te['pred_holt_winters'] = hw.forecast(HORIZON) # Model 3: Holt-Winters
    for m in MODELS:
        mae, rmse, mape = metrics(te['demand'], te[f'pred_{m}'])
        results.append({'product': product, 'model': m,
                        'MAE': mae, 'RMSE': rmse, 'MAPE_pct': mape})
    parts.append(te)

results = pd.DataFrame(results).round(2)
summary = (results.groupby('model')[['MAE', 'RMSE', 'MAPE_pct']]
           .mean().round(2).sort_values('MAPE_pct'))
results.to_csv('outputs/model_results_by_product.csv', index=False)
summary.to_csv('outputs/model_summary.csv')

print('Average error on the 26-week exam (lower is better):')
print(summary)

# Chart: actual vs predicted for each product
all_test = pd.concat(parts)
products = sorted(all_test['product'].unique())
fig, axes = plt.subplots(len(products), 1, figsize=(11, 4 * len(products)), squeeze=False)
for ax, product in zip(axes.flatten(), products):
    g = all_test[all_test['product'] == product]
    ax.plot(g['date'], g['demand'], 'k-', linewidth=2, label='Actual')
    for m in ['seasonal_naive', 'holt_winters', 'random_forest']:
        ax.plot(g['date'], g[f'pred_{m}'], '--', label=m)
    ax.set_title(product)
    ax.legend()
plt.tight_layout()
plt.savefig('outputs/03_model_comparison.png', dpi=150)
plt.close()
print('Saved outputs/03_model_comparison.png')
