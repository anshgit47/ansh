import streamlit as st
import pandas as pd
import io
from utils import load_data, plot_series, train_arima_and_forecast, get_summary
st.set_page_config(page_title='Stock Time Series Analyzer', layout='wide')
st.title('Stock Market — Time Series Analysis (Replit-ready)')
st.markdown('Upload a CSV with at least two columns: **Date** and **Close**. Date should be parseable.')
uploaded_file = st.file_uploader('Upload CSV file', type=['csv'])
sample_col = st.checkbox('Use sample CSV (sample.csv) included', value=False)
if sample_col and not uploaded_file:
    uploaded_file = open('sample.csv','rb')
if uploaded_file is not None:
    try:
        df = load_data(uploaded_file)
    except Exception as e:
        st.error(f'Error parsing file: {e}')
        st.stop()
    st.subheader('Data (first 10 rows)')
    st.dataframe(df.head(10))
    st.write('Date range:', df.index.min().date(), '—', df.index.max().date())
    st.sidebar.header('Preprocessing & model')
    freq = st.sidebar.selectbox('Resample frequency (for regularity)', ['D','B','W','M'], index=1)
    resample = st.sidebar.checkbox('Resample & forward-fill to regular frequency', value=True)
    if resample:
        df = df.resample(freq).ffill()
    st.subheader('Time Series Plot')
    fig = plot_series(df['Close'], title='Close Price')
    st.pyplot(fig)
    st.subheader('ARIMA Forecast')
    periods = st.sidebar.number_input('Forecast periods', min_value=1, max_value=365, value=30)
    p = st.sidebar.number_input('AR order (p)', min_value=0, value=1)
    d = st.sidebar.number_input('Diff order (d)', min_value=0, value=1)
    q = st.sidebar.number_input('MA order (q)', min_value=0, value=0)
    if st.sidebar.button('Train & Forecast'):
        with st.spinner('Training ARIMA — this may take a moment'):
            model, forecast, conf_int = train_arima_and_forecast(df['Close'], order=(p,d,q), periods=int(periods))
        st.success('Done.')
        st.subheader('Forecast Plot')
        fig2 = plot_series(df['Close'], title='Close Price with Forecast', forecast=forecast, conf_int=conf_int)
        st.pyplot(fig2)
        out = pd.concat([df['Close'], forecast.rename('Forecast')], axis=1)
        csv = out.reset_index().to_csv(index=False).encode('utf-8')
        st.download_button('Download forecast CSV', csv, file_name='forecast.csv', mime='text/csv')
        st.subheader('Model Summary')
        st.text(get_summary(model))
else:
    st.info('Upload a CSV or check "Use sample CSV" to try the included sample data.')
