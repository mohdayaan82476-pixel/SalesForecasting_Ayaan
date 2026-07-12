import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Modeling libraries
import statsmodels.api as sm
from statsmodels.tsa.statespace.sarimax import SARIMAX
from prophet import Prophet
import xgboost as xgb
from sklearn.ensemble import IsolationForest
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

import logging
logging.getLogger('cmdstanpy').setLevel(logging.ERROR)
logging.getLogger('prophet').setLevel(logging.ERROR)

warnings.filterwarnings('ignore')

# Create target directory
os.makedirs('charts', exist_ok=True)

# Plotting Configuration
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['figure.dpi'] = 150
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12

# ---------------------------------------------------------
# DATA LOADING & CLEANING
# ---------------------------------------------------------
print("Loading dataset...")
df = pd.read_csv('train.csv')

# Clean Date Columns
df['Order Date'] = pd.to_datetime(df['Order Date'], format='%d/%m/%Y')
df['Ship Date'] = pd.to_datetime(df['Ship Date'], format='%d/%m/%Y')

# Handling Missing Values
postal_code_mode = df['Postal Code'].mode()[0]
df['Postal Code'] = df['Postal Code'].fillna(postal_code_mode)
df = df.drop_duplicates()

# Feature Engineering
df['Year'] = df['Order Date'].dt.year
df['Month'] = df['Order Date'].dt.month
df['Quarter'] = df['Order Date'].dt.quarter
df['Week'] = df['Order Date'].dt.isocalendar().week.astype(int)
df['Day_of_Week'] = df['Order Date'].dt.dayofweek
df['Shipping_Days'] = (df['Ship Date'] - df['Order Date']).dt.days

def map_season(month):
    if month in [12, 1, 2]: return 'Winter'
    elif month in [3, 4, 5]: return 'Spring'
    elif month in [6, 7, 8]: return 'Summer'
    else: return 'Autumn'
df['Season'] = df['Month'].apply(map_season)

# Aggregated Series
monthly_sales = df.resample('ME', on='Order Date')['Sales'].sum().to_frame()
monthly_sales.index.name = 'Date'

weekly_sales = df.resample('W', on='Order Date')['Sales'].sum().to_frame()
weekly_sales.index.name = 'Date'

train_ts = monthly_sales.iloc[:-3]
test_ts = monthly_sales.iloc[-3:]

# ---------------------------------------------------------
# Chart 1: monthly_sales.png
# ---------------------------------------------------------
print("Generating monthly_sales.png...")
plt.figure(figsize=(12, 6))
plt.plot(monthly_sales.index, monthly_sales['Sales'], marker='o', linewidth=2.5, color='#1f77b4')
plt.title('Monthly Sales Trend Over Time (2015-2018)', fontweight='bold', pad=15)
plt.xlabel('Date', fontsize=12)
plt.ylabel('Monthly Sales ($)', fontsize=12)
plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda x, loc: "{:,}".format(int(x))))
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig('charts/monthly_sales.png', dpi=300)
plt.close()

# ---------------------------------------------------------
# Chart 2: seasonality.png
# ---------------------------------------------------------
print("Generating seasonality.png...")
seasonal_sales = df.groupby('Season')['Sales'].agg(['sum', 'mean']).reset_index()
season_order = ['Spring', 'Summer', 'Autumn', 'Winter']
seasonal_sales['Season'] = pd.Categorical(seasonal_sales['Season'], categories=season_order, ordered=True)
seasonal_sales = seasonal_sales.sort_values('Season')

fig, ax1 = plt.subplots(figsize=(10, 5))
sns.barplot(data=seasonal_sales, x='Season', y='sum', ax=ax1, palette='coolwarm', alpha=0.8)
ax1.set_ylabel('Total Revenue ($)', color='b', fontsize=12)
ax1.tick_params(axis='y', labelcolor='b')
ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, loc: "{:,}".format(int(x))))

ax2 = ax1.twinx()
sns.lineplot(data=seasonal_sales, x='Season', y='mean', marker='o', color='r', sort=False, linewidth=2.5, ax=ax2)
ax2.set_ylabel('Average Order Sales ($)', color='r', fontsize=12)
ax2.tick_params(axis='y', labelcolor='r')

plt.title('Total & Average Sales by Season', fontweight='bold', pad=15)
plt.tight_layout()
plt.savefig('charts/seasonality.png', dpi=300)
plt.close()

# ---------------------------------------------------------
# FORECAST MODELS TRAINING (TEST & OUT-OF-SAMPLE)
# ---------------------------------------------------------
print("Training forecasting models...")

# 1. SARIMA Model
# Test Fit
sarima_model = SARIMAX(train_ts['Sales'], order=(1, 1, 1), seasonal_order=(1, 1, 1, 12), enforce_stationarity=False, enforce_invertibility=False)
sarima_fit = sarima_model.fit(disp=False)
sarima_forecast = sarima_fit.forecast(steps=3)

# Future Forecast
full_sarima = SARIMAX(monthly_sales['Sales'], order=(1, 1, 1), seasonal_order=(1, 1, 1, 12), enforce_stationarity=False, enforce_invertibility=False)
full_sarima_fit = full_sarima.fit(disp=False)
future_sarima = full_sarima_fit.forecast(steps=3)

# 2. Prophet Model
# Test Fit
prophet_train = train_ts.reset_index().rename(columns={'Date': 'ds', 'Sales': 'y'})
prophet_model = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
prophet_model.fit(prophet_train)
prophet_future = prophet_model.make_future_dataframe(periods=3, freq='ME')
prophet_pred = prophet_model.predict(prophet_future)
prophet_forecast = prophet_pred.iloc[-3:]['yhat'].values

# Future Forecast
full_prophet_df = monthly_sales.reset_index().rename(columns={'Date': 'ds', 'Sales': 'y'})
full_prophet = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
full_prophet.fit(full_prophet_df)
future_dates = full_prophet.make_future_dataframe(periods=3, freq='ME')
future_prophet_pred = full_prophet.predict(future_dates)
future_prophet = future_prophet_pred.iloc[-3:]['yhat'].values

# 3. XGBoost Model
# Prepare features
df_xgb = monthly_sales.copy()
for l in [1, 2, 3, 12]:
    df_xgb[f'lag_{l}'] = df_xgb['Sales'].shift(l)
df_xgb['month'] = df_xgb.index.month
df_xgb['quarter'] = df_xgb.index.quarter
df_xgb['year'] = df_xgb.index.year
df_xgb_clean = df_xgb.dropna()

# Test Fit
train_xgb_data = df_xgb_clean.iloc[:-3]
X_train = train_xgb_data.drop(columns=['Sales'])
y_train = train_xgb_data['Sales']
xgb_model = xgb.XGBRegressor(n_estimators=150, max_depth=4, learning_rate=0.08, random_state=42)
xgb_model.fit(X_train, y_train)

# Recursive Forecasting on Test Set
history = train_ts['Sales'].tolist()
xgb_forecast = []
for i in range(3):
    target_date = test_ts.index[i]
    features = {
        'lag_1': [history[-1]],
        'lag_2': [history[-2]],
        'lag_3': [history[-3]],
        'lag_12': [history[-12]],
        'month': [target_date.month],
        'quarter': [target_date.quarter],
        'year': [target_date.year]
    }
    X_pred = pd.DataFrame(features)
    pred_val = xgb_model.predict(X_pred)[0]
    xgb_forecast.append(pred_val)
    history.append(pred_val)

# Future Forecast
full_xgb_model = xgb.XGBRegressor(n_estimators=150, max_depth=4, learning_rate=0.08, random_state=42)
full_xgb_model.fit(df_xgb_clean.drop(columns=['Sales']), df_xgb_clean['Sales'])

future_idx = pd.date_range(start='2019-01-31', periods=3, freq='ME')
history_full = monthly_sales['Sales'].tolist()
future_xgb = []
for i in range(3):
    target_date = future_idx[i]
    features = {
        'lag_1': [history_full[-1]],
        'lag_2': [history_full[-2]],
        'lag_3': [history_full[-3]],
        'lag_12': [history_full[-12]],
        'month': [target_date.month],
        'quarter': [target_date.quarter],
        'year': [target_date.year]
    }
    X_pred = pd.DataFrame(features)
    pred_val = full_xgb_model.predict(X_pred)[0]
    future_xgb.append(pred_val)
    history_full.append(pred_val)

# Convert outputs to Series
sarima_forecast = pd.Series(sarima_forecast, index=test_ts.index)
prophet_forecast = pd.Series(prophet_forecast, index=test_ts.index)
xgb_forecast = pd.Series(xgb_forecast, index=test_ts.index)

future_sarima.index = future_idx
future_prophet_series = pd.Series(future_prophet, index=future_idx)
future_xgb_series = pd.Series(future_xgb, index=future_idx)

# ---------------------------------------------------------
# Chart 3: forecast_sarima.png
# ---------------------------------------------------------
print("Generating forecast_sarima.png...")
plt.figure(figsize=(12, 6))
plt.plot(monthly_sales.index[-15:], monthly_sales['Sales'].iloc[-15:], marker='o', label='Historical Sales', color='black', linewidth=2)
plt.plot(test_ts.index, sarima_forecast, marker='^', label='SARIMA (Test Fit)', linestyle='--', color='#1f77b4')
plt.plot(future_idx, future_sarima, marker='^', label='SARIMA Future Forecast', color='#1f77b4', linewidth=2.5)
plt.title('SARIMA Model Sales Forecast & Projections', fontweight='bold', pad=15)
plt.xlabel('Date', fontsize=12)
plt.ylabel('Sales ($)', fontsize=12)
plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda x, loc: "{:,}".format(int(x))))
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig('charts/forecast_sarima.png', dpi=300)
plt.close()

# ---------------------------------------------------------
# Chart 4: forecast_prophet.png
# ---------------------------------------------------------
print("Generating forecast_prophet.png...")
plt.figure(figsize=(12, 6))
plt.plot(monthly_sales.index[-15:], monthly_sales['Sales'].iloc[-15:], marker='o', label='Historical Sales', color='black', linewidth=2)
plt.plot(test_ts.index, prophet_forecast, marker='v', label='Prophet (Test Fit)', linestyle='--', color='#2ca02c')
plt.plot(future_idx, future_prophet_series, marker='v', label='Prophet Future Forecast', color='#2ca02c', linewidth=2.5)
plt.title('Facebook Prophet Model Sales Forecast & Projections', fontweight='bold', pad=15)
plt.xlabel('Date', fontsize=12)
plt.ylabel('Sales ($)', fontsize=12)
plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda x, loc: "{:,}".format(int(x))))
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig('charts/forecast_prophet.png', dpi=300)
plt.close()

# ---------------------------------------------------------
# Chart 5: forecast_xgboost.png
# ---------------------------------------------------------
print("Generating forecast_xgboost.png...")
plt.figure(figsize=(12, 6))
plt.plot(monthly_sales.index[-15:], monthly_sales['Sales'].iloc[-15:], marker='o', label='Historical Sales', color='black', linewidth=2)
plt.plot(test_ts.index, xgb_forecast, marker='s', label='XGBoost (Test Fit)', linestyle='--', color='#d62728')
plt.plot(future_idx, future_xgb_series, marker='s', label='XGBoost Future Forecast', color='#d62728', linewidth=2.5)
plt.title('XGBoost Model Sales Forecast & Projections', fontweight='bold', pad=15)
plt.xlabel('Date', fontsize=12)
plt.ylabel('Sales ($)', fontsize=12)
plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda x, loc: "{:,}".format(int(x))))
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig('charts/forecast_xgboost.png', dpi=300)
plt.close()

# ---------------------------------------------------------
# Chart 6: anomalies.png
# ---------------------------------------------------------
print("Generating anomalies.png...")
# 1. Isolation Forest Anomaly Detection
iso_forest = IsolationForest(contamination=0.04, random_state=42)
weekly_sales['Iso_Anomaly'] = iso_forest.fit_predict(weekly_sales[['Sales']])
weekly_sales['Iso_Anomaly'] = weekly_sales['Iso_Anomaly'].map({1: 0, -1: 1})

# 2. Z-Score Anomaly Detection
mean_w = weekly_sales['Sales'].mean()
std_w = weekly_sales['Sales'].std()
weekly_sales['Z_Score'] = (weekly_sales['Sales'] - mean_w) / std_w
weekly_sales['Z_Anomaly'] = (weekly_sales['Z_Score'].abs() > 2.0).astype(int)

plt.figure(figsize=(15, 6))
plt.plot(weekly_sales.index, weekly_sales['Sales'], color='gray', alpha=0.5, label='Weekly Sales')

# Overlay Isolation Forest Anomalies
iso_anom_points = weekly_sales[weekly_sales['Iso_Anomaly'] == 1]
plt.scatter(iso_anom_points.index, iso_anom_points['Sales'], color='red', marker='o', s=80, label='Isolation Forest Anomaly')

# Overlay Z-Score Anomalies
z_anom_points = weekly_sales[weekly_sales['Z_Anomaly'] == 1]
plt.scatter(z_anom_points.index, z_anom_points['Sales'], color='orange', marker='x', s=100, label='Z-Score Anomaly')

plt.title('Weekly Sales Anomaly Detection Comparison: Isolation Forest vs Z-Score', fontweight='bold', pad=15)
plt.xlabel('Date', fontsize=12)
plt.ylabel('Weekly Sales ($)', fontsize=12)
plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda x, loc: "{:,}".format(int(x))))
plt.legend()
plt.tight_layout()
plt.savefig('charts/anomalies.png', dpi=300)
plt.close()

# ---------------------------------------------------------
# Chart 7: clusters.png
# ---------------------------------------------------------
print("Generating clusters.png...")
sub_features = pd.DataFrame(index=df['Sub-Category'].unique())
sub_features['Total_Sales'] = df.groupby('Sub-Category')['Sales'].sum()
sub_features['AOV'] = df.groupby('Sub-Category').apply(lambda x: x['Sales'].sum() / x['Order ID'].nunique())

yearly = df.groupby(['Sub-Category', 'Year'])['Sales'].sum().unstack(fill_value=0)
early = yearly[2015] + yearly[2016]
recent = yearly[2017] + yearly[2018]
sub_features['Growth_Rate'] = (recent - early) / (early + 1.0)

monthly = df.groupby(['Sub-Category', pd.Grouper(key='Order Date', freq='ME')])['Sales'].sum().unstack(fill_value=0)
sub_features['Volatility'] = monthly.std(axis=1) / (monthly.mean(axis=1) + 1.0)

scaler = StandardScaler()
scaled_features = scaler.fit_transform(sub_features)

kmeans = KMeans(n_clusters=3, init='k-means++', random_state=42)
sub_features['Cluster'] = kmeans.fit_predict(scaled_features)

pca = PCA(n_components=2)
pca_res = pca.fit_transform(scaled_features)
sub_features['PCA1'] = pca_res[:, 0]
sub_features['PCA2'] = pca_res[:, 1]

plt.figure(figsize=(10, 8))
sns.scatterplot(data=sub_features, x='PCA1', y='PCA2', hue='Cluster', palette='Set1', s=120, style='Cluster')

# Annotate points with Sub-Category names
for name, row in sub_features.iterrows():
    plt.text(row['PCA1'] + 0.08, row['PCA2'] + 0.08, name, fontsize=9, alpha=0.85, fontweight='semibold')

plt.title('Sub-Category Demand Segments Visualized via PCA', fontweight='bold', pad=15)
plt.xlabel('Principal Component 1', fontsize=12)
plt.ylabel('Principal Component 2', fontsize=12)
plt.legend(title='Demand Cluster')
plt.tight_layout()
plt.savefig('charts/clusters.png', dpi=300)
plt.close()

# ---------------------------------------------------------
# Chart 8: category_forecast.png
# ---------------------------------------------------------
print("Generating category_forecast.png...")
subsets = [('Category', 'Technology'), ('Region', 'West')]
fig, axes = plt.subplots(2, 1, figsize=(12, 10), sharex=False)

for idx, (col, val) in enumerate(subsets):
    sub_df = df[df[col] == val]
    sub_ts = sub_df.resample('ME', on='Order Date')['Sales'].sum().to_frame()
    sub_ts.columns = ['Sales']
    
    # Fit Prophet
    prophet_sub_df = sub_ts.reset_index().rename(columns={'Order Date': 'ds', 'Sales': 'y'})
    sub_model = Prophet(yearly_seasonality=True, daily_seasonality=False, weekly_seasonality=False)
    sub_model.fit(prophet_sub_df)
    
    sub_future = sub_model.make_future_dataframe(periods=3, freq='ME')
    sub_forecast = sub_model.predict(sub_future)
    
    ax = axes[idx]
    ax.plot(sub_ts.index[-18:], sub_ts['Sales'].iloc[-18:], marker='o', color='black', label=f'Historical {val}')
    ax.plot(sub_forecast['ds'].iloc[:-3], sub_forecast['yhat'].iloc[:-3], linestyle='--', color='#1f77b4', label='Prophet Fit')
    ax.plot(sub_forecast['ds'].iloc[-3:], sub_forecast['yhat'].iloc[-3:], marker='s', color='#d62728', linewidth=2, label='3-Month Forecast')
    
    ax.set_title(f'3-Month Demand Forecast for {col}: {val}', fontweight='bold')
    ax.set_ylabel('Sales ($)')
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, loc: "{:,}".format(int(x))))
    ax.legend(loc='upper left')
    ax.grid(True, linestyle='--', alpha=0.5)

plt.xlabel('Date', fontsize=12)
plt.tight_layout()
plt.savefig('charts/category_forecast.png', dpi=300)
plt.close()

print("All charts generated and saved in the 'charts' folder at 300 DPI successfully!")
