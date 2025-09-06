import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
import io
def load_data(f):
    # Accepts uploaded file-like object or path string
    if hasattr(f, 'read'):
        raw = f.read()
        # if bytes, decode
        if isinstance(raw, bytes):
            raw = raw.decode('utf-8', errors='ignore')
        df = pd.read_csv(io.StringIO(raw))
    else:
        df = pd.read_csv(f)
    # Try to find a date column
    date_cols = [c for c in df.columns if 'date' in c.lower()]
    if not date_cols:
        # fallback: first column
        date_col = df.columns[0]
    else:
        date_col = date_cols[0]
    df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
    df = df.dropna(subset=[date_col])
    df = df.set_index(date_col).sort_index()
    # Find close-like column
    close_cols = [c for c in df.columns if 'close' in c.lower() or 'adj' in c.lower()]
    if not close_cols:
        # fallback: numeric column excluding index
        numeric = df.select_dtypes(include=['number']).columns.tolist()
        if not numeric:
            raise ValueError('No numeric columns found for price data.')
        close_col = numeric[0]
    else:
        close_col = close_cols[0]
    df = df[[close_col]].rename(columns={close_col: 'Close'})
    return df

def plot_series(series, title=None, forecast=None, conf_int=None):
    fig, ax = plt.subplots(figsize=(10,4))
    ax.plot(series.index, series.values)
    if forecast is not None:
        ax.plot(forecast.index, forecast.values)
        if conf_int is not None:
            ax.fill_between(conf_int.index, conf_int.iloc[:,0], conf_int.iloc[:,1], alpha=0.2)
    ax.set_title(title or 'Time Series')
    ax.set_xlabel('Date')
    ax.set_ylabel('Value')
    fig.tight_layout()
    return fig

def train_arima_and_forecast(series, order=(1,1,0), periods=30):
    series = series.dropna()
    model = ARIMA(series, order=order).fit()
    pred = model.get_forecast(steps=periods)
    forecast = pred.predicted_mean
    forecast.index = pd.date_range(start=series.index[-1] + pd.Timedelta(1, unit='D'), periods=periods, freq='D')
    conf_int = pred.conf_int()
    conf_int.index = forecast.index
    return model, forecast, conf_int

def get_summary(model):
    try:
        return model.summary().as_text()
    except Exception as e:
        return str(e)
