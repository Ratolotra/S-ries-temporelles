import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import statsmodels.api as sm
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller, acf, pacf
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
import pmdarima as pm
from scipy import stats
import io
import base64
from datetime import timedelta

st.set_page_config(page_title="Décomposition + ARIMA/SARIMA", layout="wide")
st.title("Décomposition + Modélisation ARIMA / SARIMA")

# === Sidebar ===
st.sidebar.header("1. Données")
uploaded_file = st.sidebar.file_uploader("CSV ou Excel", type=["csv", "xlsx"])

if uploaded_file:
    df = pd.read_csv(uploaded_file) if uploaded_file.name.endswith('.csv') else pd.read_excel(uploaded_file)
    st.write("Aperçu", df.head())

    date_col = st.sidebar.selectbox("Colonne date", df.columns)
    value_col = st.sidebar.selectbox("Colonne valeur", df.columns)

    df[date_col] = pd.to_datetime(df[date_col])
    ts = df.set_index(date_col)[value_col].sort_index().asfreq('MS')  # Mensuel par défaut, change si besoin
    ts = ts.dropna()

    if len(ts) < 24:
        st.error("Au moins 24 observations nécessaires")
        st.stop()

    # === Onglets ===
    tab1, tab2, tab3 = st.tabs(["Décomposition", "ARIMA / SARIMA", "Prévisions & Diagnostic"])

    # ──────────────────────────
    # TAB 1 : Décomposition
    # ──────────────────────────
    with tab1:
        st.subheader("Décomposition classique")
        period = st.number_input("Période saisonnière", min_value=2, value=12)
        model_dec = st.radio("Modèle", ["additive", "multiplicative"], horizontal=True, key="dec")

        if st.button("Lancer la décomposition"):
            dec = seasonal_decompose(ts, model=model_dec, period=period, extrapolate_trend='freq')
            fig = make_subplots(rows=4, cols=1, subplot_titles=("Observée", "Tendance", "Saisonnalité", "Résidu"))
            fig.add_trace(go.Scatter(x=ts.index, y=ts, name="Observée"), row=1, col=1)
            fig.add_trace(go.Scatter(x=ts.index, y=dec.trend, name="Tendance"), row=2, col=1)
            fig.add_trace(go.Scatter(x=ts.index, y=dec.seasonal, name="Saisonnalité"), row=3, col=1)
            fig.add_trace(go.Scatter(x=ts.index, y=dec.resid, name="Résidu"), row=4, col=1)
            fig.update_layout(height=800, title=f"Décomposition {model_dec}")
            st.plotly_chart(fig, use_container_width=True)

    # ──────────────────────────
    # TAB 2 : Modélisation ARIMA / SARIMA
    # ──────────────────────────
    with tab2:
        st.subheader("Choix du modèle")

        method = st.radio("Méthode de sélection", ["Auto-ARIMA (recommandé)", "Paramètres manuels"])

        if method == "Auto-ARIMA (recommandé)":
            seasonal = st.checkbox("Modèle saisonnier (SARIMA)", value=True)
            with st.spinner("Recherche des meilleurs paramètres (pmdarima)..."):
                if seasonal:
                    auto_model = pm.auto_arima(ts,
                                               seasonal=True,
                                               m=period,
                                               start_p=0, start_q=0,
                                               max_p=3, max_q=3,
                                               start_P=0, start_Q=0,
                                               max_P=2, max_Q=2,
                                               d=None, D=None,
                                               trace=False,
                                               error_action='ignore',
                                               suppress_warnings=True,
                                               stepwise=True)
                    order = auto_model.order
                    seasonal_order = auto_model.seasonal_order
                    st.success(f"Meilleur modèle : SARIMA{order}x{seasonal_order} (m={period})")
                else:
                    auto_model = pm.auto_arima(ts, seasonal=False, trace=False, stepwise=True)
                    order = auto_model.order
                    seasonal_order = (0,0,0,0)
                    st.success(f"Meilleur modèle : ARIMA{order}")

                model_fit = auto_model.fit(ts)

        else:  # Manuel
            col1, col2 = st.columns(2)
            with col1:
                p = st.slider("p (AR)", 0, 5, 1)
                d = st.slider("d (diff)", 0, 2, 1)
                q = st.slider("q (MA)", 0, 5, 1)
            with col2:
                seasonal = st.checkbox("SARIMA", value=True)
                if seasonal:
                    P = st.slider("P", 0, 2, 1)
                    D = st.slider("D", 0, 1, 1)
                    Q = st.slider("Q", 0, 2, 1)
                else:
                    P,D,Q = 0,0,0

            order = (p,d,q)
            seasonal_order = (P,D,Q,period) if seasonal else (0,0,0,0)

            if st.button("Ajuster le modèle"):
                with st.spinner("Ajustement en cours..."):
                    if seasonal:
                        model = SARIMAX(ts, order=order, seasonal_order=seasonal_order, enforce_stationarity=False, enforce_invertibility=False)
                    else:
                        model = ARIMA(ts, order=order)
                    model_fit = model.fit(disp=False)
                    st.success("Modèle ajusté !")

        # Affichage des résultats
        if 'model_fit' in locals():
            st.write(model_fit.summary())

            # Résidus
            resid = model_fit.resid
            fig_resid = make_subplots(rows=2, cols=2, subplot_titles=("Résidus", "ACF résidus", "Histogramme", "Q-Q Plot"))
            fig_resid.add_trace(go.Scatter(y=resid, mode='lines', name='Résidus'), row=1, col=1)
            fig_resid.add_trace(go.Scatter(x=np.arange(len(acf(resid))), y=acf(resid), mode='markers'), row=1, col=2)
            fig_resid.add_trace(go.Histogram(x=resid, nbinsx=30, name='Histogramme'), row=2, col=1)
            sm.qqplot(resid, line='45', fit=True, ax=fig_resid.add_trace(go.Scatter(), row=2, col=2).select_subplots())
            fig_resid.update_layout(height=600)
            st.plotly_chart(fig_resid, use_container_width=True)

    # ──────────────────────────
    # TAB 3 : Prévisions
    # ──────────────────────────
    with tab3:
        if 'model_fit' in locals():
            st.subheader("Prévisions")
            horizon = st.slider("Horizon de prévision (périodes)", 1, 36, 12)

            forecast = model_fit.get_forecast(steps=horizon)
            forecast_mean = forecast.predicted_mean
            conf_int = forecast.conf_int(alpha=0.05)

            # Graphique
            fig_fc = go.Figure()
            fig_fc.add_trace(go.Scatter(x=ts.index, y=ts, name="Observé"))
            fig_fc.add_trace(go.Scatter(x=forecast_mean.index, y=forecast_mean, name="Prévision", line=dict(dash='dash')))
            fig_fc.add_trace(go.Scatter(x=conf_int.index, y=conf_int.iloc[:,0], name="IC 95% inf", line=dict(width=0)))
            fig_fc.add_trace(go.Scatter(x=conf_int.index, y=conf_int.iloc[:,1], name="IC 95% sup", fill='tonexty', fillcolor='rgba(0,100,80,0.2)'))
            fig_fc.update_layout(title=f"Prévision {'SARIMA' if seasonal_order[0]+seasonal_order[3]>0 else 'ARIMA'}", height=600)
            st.plotly_chart(fig_fc, use_container_width=True)

            # Téléchargement prévisions
            forecast_df = pd.DataFrame({
                'date': forecast_mean.index,
                'prevision': forecast_mean.values,
                'lower_95': conf_int.iloc[:,0].values,
                'upper_95': conf_int.iloc[:,1].values
            })
            csv = forecast_df.to_csv(index=False).encode()
            st.download_button("Télécharger les prévisions", csv, "prevision_arima.csv", "text/csv")

else:
    st.info("Chargez vos données pour commencer")