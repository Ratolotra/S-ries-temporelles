# app_complete.py
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.holtwinters import SimpleExpSmoothing, Holt, ExponentialSmoothing
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
import pmdarima as pm
from sklearn.metrics import mean_squared_error
import warnings
warnings.filterwarnings("ignore")

# =============================================
# DONNÉES PAR DÉFAUT (ventes mensuelles 6 ans)
# =============================================
@st.cache_data
def get_default_data():
    np.random.seed(123)
    dates = pd.date_range("2018-01-01", periods=72, freq="MS")
    trend = np.linspace(100000, 300000, 72) + np.random.normal(0, 5000, 72)
    saison = 40000 * np.sin(2 * np.pi * np.arange(72) / 12)
    bruit = np.random.normal(0, 10000, 72)
    ventes = trend + saison + bruit
    ventes = np.maximum(ventes, 70000)
    
    return pd.DataFrame({"date": dates, "ventes": ventes.astype(int)})

# =============================================
# APP
# =============================================
st.set_page_config(page_title="Prévision complète", layout="wide")
st.title("Décomposition + Lissage Exponentiel + ARIMA/SARIMA")

# Sidebar
st.sidebar.header("Source des données")
source = st.sidebar.radio("Choisir", ["Données de démonstration", "Charger mon fichier"])

if source == "Charger mon fichier":
    uploaded = st.sidebar.file_uploader("CSV ou Excel", type=["csv", "xlsx"])
    if uploaded is None:
        st.info("Ou utilise les données de démo à gauche")
        st.stop()
    df = pd.read_csv(uploaded) if uploaded.name.endswith('.csv') else pd.read_excel(uploaded)
else:
    st.success("Données de démonstration chargées (6 ans de ventes mensuelles)")
    df = get_default_data()

# Sélection colonnes
if "date" not in df.columns:
    date_col = st.sidebar.selectbox("Colonne date", df.columns)
    value_col = st.sidebar.selectbox("Colonne valeur", df.columns)
else:
    date_col, value_col = "date", "ventes"

df[date_col] = pd.to_datetime(df[date_col])
ts = df.set_index(date_col)[value_col].sort_index().asfreq("MS").dropna()

st.line_chart(ts, use_container_width=True)
st.write(f"**{len(ts)} observations** – fréquence mensuelle")

# =============================================
# ONGLETS
# =============================================
tab1, tab2, tab3, tab4 = st.tabs(["Décomposition", "Lissage Exponentiel", "ARIMA/SARIMA", "Comparaison modèles"])

# ────────────────────── 1. Décomposition ──────────────────────
with tab1:
    st.subheader("Décomposition saisonnière")
    period = st.slider("Période saisonnière", 2, 52, 12, key="dec")
    model_dec = st.radio("Modèle", ["additive", "multiplicative"], horizontal=True, key="dec2")
    if st.button("Décomposer", key="dec_btn"):
        dec = seasonal_decompose(ts, model=model_dec, period=period)
        fig = make_subplots(rows=4, cols=1, subplot_titles=("Observée", "Tendance", "Saisonnalité", "Résidus"))
        for i, comp in enumerate([dec.observed, dec.trend, dec.seasonal, dec.resid]):
            fig.add_trace(go.Scatter(x=comp.index, y=comp, name=comp.name), row=i+1, col=1)
        fig.update_layout(height=800)
        st.plotly_chart(fig, use_container_width=True)

# ────────────────────── 2. Lissage Exponentiel ──────────────────────
with tab2:
    st.subheader("Lissage exponentiel (Simple, Holt, Holt-Winters)")

    model_type = st.selectbox("Type de modèle", 
        ["Lissage simple (sans tendance ni saison)", 
         "Holt (tendance linéaire)", 
         "Holt-Winters (tendance + saisonnalité)"])

    horizon = st.slider("Horizon de prévision", 1, 36, 12, key="exp_horizon")

    if st.button("Ajuster et prévoir", key="exp_fit"):
        with st.spinner("Calcul en cours..."):
            if model_type == "Lissage simple (sans tendance ni saison)":
                model = SimpleExpSmoothing(ts).fit(optimized=True)
            elif model_type == "Holt (tendance linéaire)":
                model = Holt(ts, initialization_method="estimated").fit(optimized=True)
            else:  # Holt-Winters
                seasonal = st.radio("Type saisonnalité", ["additive", "multiplicative"], horizontal=True)
                model = ExponentialSmoothing(ts, trend="add", seasonal=seasonal, seasonal_periods=12).fit(optimized=True)

            forecast = model.forecast(horizon)
            fitted = model.fittedvalues

            # Graphique
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=ts.index, y=ts, name="Observé"))
            fig.add_trace(go.Scatter(x=ts.index, y=fitted, name="Ajusté"))
            future_dates = pd.date_range(ts.index[-1] + pd.DateOffset(months=1), periods=horizon, freq="MS")
            fig.add_trace(go.Scatter(x=future_dates, y=forecast, name="Prévision", line=dict(dash="dash")))
            fig.update_layout(title=f"{model_type}", height=600)
            st.plotly_chart(fig, use_container_width=True)

            # Résultats
            st.write(model.summary())
            st.session_state.exp_forecast = forecast
            st.session_state.exp_model = model

# ────────────────────── 3. ARIMA / SARIMA ──────────────────────
with tab3:
    st.subheader("ARIMA / SARIMA")
    method = st.radio("Méthode", ["Auto-ARIMA (recommandé)", "Manuel"], key="arima_method")

    if method == "Auto-ARIMA (recommandé)":
        seasonal = st.checkbox("SARIMA (saisonnalité)", value=True)
        if st.button("Lancer Auto-ARIMA"):
            with st.spinner("Recherche du meilleur modèle..."):
                auto = pm.auto_arima(ts, seasonal=seasonal, m=12 if seasonal else 1,
                                   stepwise=True, suppress_warnings=True, maxiter=50)
                st.success(f"Meilleur modèle : {auto.order} × {auto.seasonal_order if seasonal else (0,0,0,0)}")
                st.write(auto.summary())
                st.session_state.arima_model = auto

    if 'arima_model' in st.session_state:
        horizon2 = st.slider("Horizon", 1, 36, 12, key="arima_h")
        forecast = st.session_state.arima_model.predict(n_periods=horizon2)
        future = pd.date_range(ts.index[-1] + pd.DateOffset(months=1), periods=horizon2, freq="MS")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=ts.index, y=ts, name="Historique"))
        fig.add_trace(go.Scatter(x=future, y=forecast, name="Prévision SARIMA", line=dict(dash="dash")))
        st.plotly_chart(fig, use_container_width=True)

# ────────────────────── 4. Comparaison des modèles ──────────────────────
with tab4:
    st.subheader("Comparaison automatique des modèles")

    if st.button("Lancer la comparaison (train/test)"):
        # Split 80% train / 20% test
        train_size = int(len(ts) * 0.8)
        train, test = ts[:train_size], ts[train_size:]

        results = []

        # 1. Holt-Winters additif
        hw_add = ExponentialSmoothing(train, trend="add", seasonal="add", seasonal_periods=12).fit()
        hw_add_pred = hw_add.forecast(len(test))
        results.append({"Modèle": "Holt-Winters additif", "RMSE": mean_squared_error(test, hw_add_pred, squared=False), "AIC": hw_add.aic})

        # 2. Holt-Winters multiplicatif
        hw_mul = ExponentialSmoothing(train, trend="add", seasonal="mul", seasonal_periods=12).fit()
        hw_mul_pred = hw_mul.forecast(len(test))
        results.append({"Modèle": "Holt-Winters multiplicatif", "RMSE": mean_squared_error(test, hw_mul_pred, squared=False), "AIC": hw_mul.aic})

        # 3. Auto-ARIMA
        auto = pm.auto_arima(train, seasonal=True, m=12, stepwise=True, suppress_warnings=True)
        auto_pred = auto.predict(n_periods=len(test))
        results.append({"Modèle": "Auto-SARIMA", "RMSE": mean_squared_error(test, auto_pred, squared=False), "AIC": auto.aic()})

        # Tableau
        df_res = pd.DataFrame(results).sort_values("RMSE")
        st.dataframe(df_res.style.highlight_min("RMSE", color="lightgreen"), use_container_width=True)

        # Graphique comparaison
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=test.index, y=test, name="Réel (test)"))
        fig.add_trace(go.Scatter(x=test.index, y=hw_add_pred, name="Holt-Winters add"))
        fig.add_trace(go.Scatter(x=test.index, y=hw_mul_pred, name="Holt-Winters mul"))
        fig.add_trace(go.Scatter(x=test.index, y=auto_pred, name="Auto-SARIMA"))
        fig.update_layout(title="Comparaison sur données de test", height=600)
        st.plotly_chart(fig, use_container_width=True)

        st.success("Comparaison terminée ! Le modèle en vert est le meilleur en RMSE.")