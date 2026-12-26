import os
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs('outputs', exist_ok=True)
df = pd.read_csv('data/demand_data.csv', parse_dates=['date'])

# --- Quick health check ---
print(df.head())
print(df.dtypes)
print('Missing values per column:')
print(df.isna().sum())
print(df.groupby('product')['demand'].describe().round(1))

# --- Chart 1: demand over time ---
fig, ax = plt.subplots(figsize=(11, 5))
for product, g in df.groupby('product'):
    ax.plot(g['date'], g['demand'], label=product)
ax.set_title('Weekly demand by product')
ax.set_xlabel('Week')
ax.set_ylabel('Units sold')
ax.legend()
plt.tight_layout()
plt.savefig('outputs/01_demand_over_time.png', dpi=150)
plt.close()

# --- Chart 2: seasonality (average demand for each week of the year) ---
df['week_of_year'] = df['date'].dt.isocalendar().week.astype(int)
seasonal = df.groupby(['week_of_year', 'product'])['demand'].mean().unstack()
seasonal.plot(figsize=(11, 5), title='Average demand by week of the year')
plt.xlabel('Week of year')
plt.ylabel('Average units')
plt.tight_layout()
plt.savefig('outputs/02_seasonality.png', dpi=150)
plt.close()

# --- Promotion effect ---
promo = df.groupby(['product', 'promo'])['demand'].mean().unstack()
promo['lift_pct'] = ((promo[1] / promo[0]) - 1) * 100
print('Average demand without (0) and with (1) a promotion:')
print(promo.round(1))
print('Saved charts to the outputs folder')
