import pandas as pd
import streamlit as st

st.set_page_config(page_title='Demand Forecast Dashboard', layout='wide')
st.title('Supply Chain Demand Forecast Dashboard')

history = pd.read_csv('data/demand_data.csv', parse_dates=['date'])
forecast = pd.read_csv('outputs/forecast.csv', parse_dates=['date'])
plan = pd.read_csv('outputs/inventory_plan.csv')
summary = pd.read_csv('outputs/model_summary.csv')

product = st.sidebar.selectbox('Choose a product', sorted(history['product'].unique()))

h = history[history['product'] == product].set_index('date')['demand'].tail(52).rename('History')
f = forecast[forecast['product'] == product].set_index('date')['forecast'].rename('Forecast')
st.subheader(f'Demand and forecast: {product}')
st.line_chart(pd.concat([h, f], axis=1))

row = plan[plan['product'] == product].iloc[0]
c1, c2, c3 = st.columns(3)
c1.metric('Forecast, next 12 weeks (units)', int(row['forecast_total']))
c2.metric('Safety stock (units)', int(row['safety_stock']))
c3.metric('Reorder point (units)', int(row['reorder_point']))

st.subheader('Model comparison on the 26-week exam (lower is better)')
st.dataframe(summary)
