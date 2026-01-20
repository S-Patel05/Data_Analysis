import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from statsmodels.tsa.statespace.sarimax import SARIMAX

print("All libraries installed successfully!")

# Load your dataset
df = pd.read_csv("aadhaar_data2.csv")

# View first rows
df.head()
df['date'] = pd.to_datetime(df['date'], dayfirst=True)

df['total_enrolments'] = (
    df['age_0_5'] +
    df['age_5_17'] +
    df['age_18_greater']
)
daily_data = (
    df.groupby('date')['total_enrolments']
    .sum()
    .reset_index()
)

daily_data.set_index('date', inplace=True)
print(daily_data.head())

daily_data = daily_data.asfreq('D')
daily_data['total_enrolments'] = daily_data['total_enrolments'].fillna(0)

plt.figure(figsize=(12,5))
plt.plot(daily_data, alpha=0.7)
plt.title("Daily Aadhaar Enrolments")
plt.xlabel("Date")
plt.ylabel("Total Enrolments")
plt.show()

daily_data['day_name'] = daily_data.index.day_name()

dow_avg = daily_data.groupby('day_name')['total_enrolments'].mean()

dow_avg = dow_avg.reindex([
    'Monday', 'Tuesday', 'Wednesday',
    'Thursday', 'Friday', 'Saturday', 'Sunday'
])

dow_avg.plot(kind='bar', figsize=(8,4))
plt.title("Average Aadhaar Enrolments by Day of Week")
plt.ylabel("Average Enrolments")
plt.show()

ts = daily_data[['total_enrolments']]

model = SARIMAX(
    ts,
    order=(1,1,1),
    seasonal_order=(1,1,1,7),
    enforce_stationarity=False,
    enforce_invertibility=False
)

results = model.fit()
print("Model trained successfully")
forecast_steps = 60

forecast = results.forecast(steps=forecast_steps)

future_dates = pd.date_range(
    start=ts.index[-1] + pd.Timedelta(days=1),
    periods=forecast_steps
)

forecast_df = pd.DataFrame(
    {'forecasted_enrolments': forecast.values},
    index=future_dates
)

print(forecast_df)

plt.figure(figsize=(12,5))
plt.plot(ts, label='Actual', alpha=0.6)
plt.plot(forecast_df, linestyle='--', label='Forecast')
plt.title("Daily Aadhaar Enrolment Forecast (Next 14 Days)")
plt.xlabel("Date")
plt.ylabel("Total Enrolments")
plt.legend()
plt.show()
