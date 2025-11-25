# app.py - Dashboard COMPLETO (Versão A)
import streamlit as st
import openmeteo_requests
import requests_cache
import pandas as pd
import numpy as np
from retry_requests import retry
import altair as alt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score
import joblib
import folium
from streamlit_folium import st_folium
import io
import base64
from folium.features import CustomIcon


st.set_page_config(page_title="Dashboard Energético - Versão A", layout="wide", page_icon="⚡")

#Sidebar
st.sidebar.title("Configurações")
st.sidebar.markdown("Filtros e opções do dashboard:")



st.sidebar.markdown("---")
st.sidebar.markdown("**Período dos dados** (padrão: todo o dataset retornado pela API)")


save_model = st.sidebar.checkbox("Salvar modelo após treino (joblib)", value=True)


st.title("Dashboard de Previsões Energéticas (Solar & Eólica)")
st.markdown(
    "Coleta dados meteorológicos de João Pessoa - PB via Open-Meteo e prevê geração de energia usando Machine Learning"
)

@st.cache_data(ttl=3600)
def fetch_openmeteo():
    cache_session = requests_cache.CachedSession('.cache', expire_after=3600)
    retry_session = retry(cache_session, retries=5, backoff_factor=0.2)
    client = openmeteo_requests.Client(session=retry_session)
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": -7.115,
        "longitude": -34.8631,
        "hourly": [
            "wind_speed_10m",
            "apparent_temperature",
            "precipitation",
            "rain",
            "temperature_80m",
            "relative_humidity_2m",
            "shortwave_radiation"
        ],
        
        "forecast_days": 3
    }
    responses = client.weather_api(url, params=params)
    response = responses[0]
    hourly = response.Hourly()
    df = pd.DataFrame({
        "Data": pd.date_range(
            start=pd.to_datetime(hourly.Time(), unit="s", utc=True),
            end=pd.to_datetime(hourly.TimeEnd(), unit="s", utc=True),
            freq=pd.Timedelta(seconds=hourly.Interval()),
            inclusive="left"
        ).tz_convert("America/Fortaleza"),
        "Velocidade do Vento (m/s)": hourly.Variables(0).ValuesAsNumpy(),
        "Temperatura Aparente (°C)": hourly.Variables(1).ValuesAsNumpy(),
        "Precipitação (mm)": hourly.Variables(2).ValuesAsNumpy(),
        "Chuva (mm)": hourly.Variables(3).ValuesAsNumpy(),
        "Temperatura a 80m (°C)": hourly.Variables(4).ValuesAsNumpy(),
        "Umidade Relativa (%)": hourly.Variables(5).ValuesAsNumpy(),
        "Radiação Solar (W/m²)": hourly.Variables(6).ValuesAsNumpy()
    })
    return df

df = fetch_openmeteo()

min_date = df["Data"].dt.date.min()
max_date = df["Data"].dt.date.max()
data_inicial = st.sidebar.date_input("Data inicial", min_date)
data_final = st.sidebar.date_input("Data final", max_date)
if data_inicial > data_final:
    st.sidebar.error("Data inicial não pode ser maior que data final.")
df_filtrado = df[(df["Data"].dt.date >= data_inicial) & (df["Data"].dt.date <= data_final)].copy()


eficiencia_painel = st.sidebar.slider("Eficiência do Painel (%)", 5, 25, 20) / 100.0
area_painel = st.sidebar.number_input("Área do conjunto de painéis (m²)", value=10.0, step=1.0)
rho = 1.225
raio = st.sidebar.number_input("Raio do rotor (m) - turbina simulada", value=1.5, step=0.1)

df_filtrado["Geração Solar (kWh)"] = df_filtrado["Radiação Solar (W/m²)"] * area_painel * eficiencia_painel / 1000.0
area_rotor = np.pi * raio**2
df_filtrado["Geração Eólica (kWh)"] = 0.5 * rho * area_rotor * (df_filtrado["Velocidade do Vento (m/s)"] ** 3) / 1000.0


df_filtrado = df_filtrado.sort_values("Data").reset_index(drop=True)
df_filtrado["Vento_Cubo"] = df_filtrado["Velocidade do Vento (m/s)"] ** 3
df_filtrado["Rad_3h"] = df_filtrado["Radiação Solar (W/m²)"].rolling(window=3, min_periods=1).sum()
df_filtrado["Hora"] = df_filtrado["Data"].dt.hour

df_filtrado["Hora_sin"] = np.sin(2 * np.pi * df_filtrado["Hora"] / 24)
df_filtrado["Hora_cos"] = np.cos(2 * np.pi * df_filtrado["Hora"] / 24)

df_filtrado["Nublado"] = (df_filtrado["Radiação Solar (W/m²)"] < 200).astype(int)


numeric_cols = [
    "Velocidade do Vento (m/s)",
    "Temperatura Aparente (°C)",
    "Precipitação (mm)",
    "Chuva (mm)",
    "Temperatura a 80m (°C)",
    "Umidade Relativa (%)",
    "Radiação Solar (W/m²)",
    "Geração Solar (kWh)",
    "Geração Eólica (kWh)",
    "Vento_Cubo",
    "Rad_3h"
]
df_filtrado[numeric_cols] = df_filtrado[numeric_cols].round(3)


st.subheader("KPIs Rápidos")
k1, k2, k3, k4 = st.columns(4)
k1.metric("Radiação Média (W/m²)", f"{df_filtrado['Radiação Solar (W/m²)'].mean():.1f}")
k2.metric("Vento Médio (m/s)", f"{df_filtrado['Velocidade do Vento (m/s)'].mean():.2f}")
k3.metric("Média Geração Solar (kWh/h)", f"{df_filtrado['Geração Solar (kWh)'].mean():.2f}")
k4.metric("Média Geração Eólica (kWh/h)", f"{df_filtrado['Geração Eólica (kWh)'].mean():.3f}")

st.subheader("Dados Meteorológicos")
st.dataframe(df_filtrado, use_container_width=True)


st.subheader("Visualizações Climáticas & Geração")
col1, col2 = st.columns(2)
with col1:
    chart_temp = alt.Chart(df_filtrado).mark_line(strokeWidth=2).encode(
        x=alt.X("Data:T", axis=alt.Axis(format="%d %Hh")),
        y=alt.Y("Temperatura a 80m (°C)", title="Temperatura (°C)"),
        tooltip=["Data", "Temperatura a 80m (°C)"]
    ).interactive().properties(height=300)
    st.altair_chart(chart_temp, use_container_width=True)
with col2:
    chart_wind = alt.Chart(df_filtrado).mark_line(strokeWidth=2).encode(
        x=alt.X("Data:T", axis=alt.Axis(format="%d %Hh")),
        y=alt.Y("Velocidade do Vento (m/s)", title="Vento (m/s)"),
        tooltip=["Data", "Velocidade do Vento (m/s)"]
    ).interactive().properties(height=300)
    st.altair_chart(chart_wind, use_container_width=True)

col3, col4 = st.columns(2)
with col3:
    chart_rad = alt.Chart(df_filtrado).mark_area(opacity=0.6).encode(
        x=alt.X("Data:T", axis=alt.Axis(format="%d %Hh")),
        y=alt.Y("Radiação Solar (W/m²)"),
        tooltip=["Data", "Radiação Solar (W/m²)"]
    ).interactive().properties(height=260)
    st.altair_chart(chart_rad, use_container_width=True)
with col4:
    df_long = df_filtrado[["Data", "Geração Solar (kWh)", "Geração Eólica (kWh)"]].melt("Data", ["Geração Solar (kWh)", "Geração Eólica (kWh)"])
    chart_gen = alt.Chart(df_long).mark_line().encode(
        x=alt.X("Data:T", axis=alt.Axis(format="%d %Hh")),
        y=alt.Y("value", title="Geração (kWh)"),
        color="variable:N",
        tooltip=["Data", "variable", "value"]
    ).interactive().properties(height=260)
    st.altair_chart(chart_gen, use_container_width=True)


st.subheader("Correlação entre variáveis")
corr = df_filtrado[numeric_cols].corr().round(2).reset_index().melt(id_vars="index")
corr.columns = ["feature_x", "feature_y", "correlation"]
heat = alt.Chart(corr).mark_rect().encode(
    x=alt.X("feature_x:N", sort=None),
    y=alt.Y("feature_y:N", sort=None),
    color="correlation:Q",
    tooltip=["feature_x", "feature_y", "correlation"]
).properties(height=400, width=600)
st.altair_chart(heat, use_container_width=False)
st.write("Tabela de correlação:")
st.dataframe(df_filtrado[numeric_cols].corr().round(3), use_container_width=True)


st.header("🤖 Machine Learning (Random Forest)")

# Features finais
features = [
    "Velocidade do Vento (m/s)",
    "Temperatura Aparente (°C)",
    "Umidade Relativa (%)",
    "Radiação Solar (W/m²)",
    "Vento_Cubo",
    "Rad_3h",
    "Hora_sin",
    "Hora_cos",
    "Nublado"
]

# Preparar X, y para solar e eólica
X = df_filtrado[features].fillna(0)
y_solar = df_filtrado["Geração Solar (kWh)"].fillna(0)
y_eolica = df_filtrado["Geração Eólica (kWh)"].fillna(0)

# Split
test_size = st.sidebar.slider("Proporção Teste (ML)", 5, 40, 20) / 100.0
X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(X, y_solar, test_size=test_size, random_state=42)
X_train_w, X_test_w, y_train_w, y_test_w = train_test_split(X, y_eolica, test_size=test_size, random_state=42)

# Padronização
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_s)
X_test_scaled = scaler.transform(X_test_s)

# Modelo Solar
rf_solar = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
with st.spinner("Treinando modelo solar..."):
    rf_solar.fit(X_train_scaled, y_train_s)
y_pred_s = rf_solar.predict(X_test_scaled)
mae_s = mean_absolute_error(y_test_s, y_pred_s)
r2_s = r2_score(y_test_s, y_pred_s)

# Cross-validation
cv_scores = cross_val_score(rf_solar, scaler.transform(X), y_solar, cv=4, scoring='r2')
st.subheader("Desempenho do Modelo Solar")
c1, c2, c3 = st.columns(3)
c1.metric("MAE (Solar)", f"{mae_s:.3f} kWh")
c2.metric("R² (Solar)", f"{r2_s:.3f}")
c3.metric("R² CV (médio)", f"{cv_scores.mean():.3f}")

# Modelo Eólico (usar mesmo scaler)
X_train_scaled_w = scaler.transform(X_train_w)
X_test_scaled_w = scaler.transform(X_test_w)
rf_wind = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
with st.spinner("Treinando modelo eólico..."):
    rf_wind.fit(X_train_scaled_w, y_train_w)
y_pred_w = rf_wind.predict(X_test_scaled_w)
mae_w = mean_absolute_error(y_test_w, y_pred_w)
r2_w = r2_score(y_test_w, y_pred_w)
cv_scores_w = cross_val_score(rf_wind, scaler.transform(X), y_eolica, cv=4, scoring='r2')

st.subheader("Desempenho do Modelo Eólico")
d1, d2, d3 = st.columns(3)
d1.metric("MAE (Eólica)", f"{mae_w:.4f} kWh")
d2.metric("R² (Eólica)", f"{r2_w:.3f}")
d3.metric("R² CV (médio)", f"{cv_scores_w.mean():.3f}")

# Mostrar gráficos Real x Previsto (Solar e Eólica)
st.markdown("### Comparação Real x Previsto (Solar)")
df_res_solar = pd.DataFrame({"Real": y_test_s.values, "Previsto": y_pred_s})
st.line_chart(df_res_solar)

st.markdown("### Comparação Real x Previsto (Eólica)")
df_res_wind = pd.DataFrame({"Real": y_test_w.values, "Previsto": y_pred_w})
st.line_chart(df_res_wind)

# Importância de features
feat_imp_s = pd.DataFrame({
    "feature": features,
    "importance": rf_solar.feature_importances_
}).sort_values("importance", ascending=False)

feat_imp_w = pd.DataFrame({
    "feature": features,
    "importance": rf_wind.feature_importances_
}).sort_values("importance", ascending=False)

st.markdown("### Importância de Features (Solar)")
st.bar_chart(feat_imp_s.set_index("feature"))

st.markdown("### Importância de Features (Eólica)")
st.bar_chart(feat_imp_w.set_index("feature"))

# Salvar modelos e scaler se opção marcada
if save_model:
    joblib.dump(rf_solar, "modelo_solar_rf.pkl")
    joblib.dump(rf_wind, "modelo_eolica_rf.pkl")
    joblib.dump(scaler, "scaler.pkl")
    st.success("Modelos e scaler salvos: modelo_solar_rf.pkl, modelo_eolica_rf.pkl, scaler.pkl")

# Previsão futura (24h) 

st.header(" Previsão Futuro (próximas 24h)")


n_future = 24
if len(df_filtrado) >= n_future:
    X_future = df_filtrado[features].tail(n_future).fillna(0)
    X_future_scaled = scaler.transform(X_future)
    pred_future_solar = rf_solar.predict(X_future_scaled)
    pred_future_wind = rf_wind.predict(X_future_scaled)
    df_future = df_filtrado[["Data"]].tail(n_future).copy()
    df_future["Pred_Solar_kWh"] = pred_future_solar
    df_future["Pred_Eolica_kWh"] = pred_future_wind
    st.markdown("Previsões para o próximo período (últimas linhas do dataset usadas como entrada):")
    st.dataframe(df_future.set_index("Data"))
  
    df_future_long = df_future.melt("Data", ["Pred_Solar_kWh", "Pred_Eolica_kWh"])
    chart_future = alt.Chart(df_future_long).mark_line(point=True).encode(
        x=alt.X("Data:T", axis=alt.Axis(format="%d %Hh")),
        y="value",
        color="variable:N",
        tooltip=["Data", "variable", "value"]
    ).interactive()
    st.altair_chart(chart_future, use_container_width=True)
else:
    st.info("Dados insuficientes para criar previsão futura de 24h.")


st.header("Localização")
m = folium.Map(location=[-7.115, -34.8631], zoom_start=11)
folium.Marker([-7.115, -34.8631], popup="João Pessoa - Ponto de Coleta", tooltip="João Pessoa").add_to(m)
st_folium(m, width=700, height=350)


st.header("📥 Exportar Dados")

df_export = df_filtrado.copy()
if 'Pred_Solar_kWh' in locals():
    df_export = df_export.merge(df_future.set_index("Data"), how="left", left_on="Data", right_index=True)

csv = df_export.to_csv(index=False).encode('utf-8')
st.download_button("📁 Baixar CSV com dados", csv, "dados_climaticos_e_previsoes.csv", "text/csv")


def file_download_link(filename):
    with open(filename, "rb") as f:
        data = f.read()
    b64 = base64.b64encode(data).decode()
    href = f'<a href="data:application/octet-stream;base64,{b64}" download="{filename}">⬇️ Download {filename}</a>'
    return href

st.markdown("### Modelos treinados")
if save_model:
    st.markdown(file_download_link("modelo_solar_rf.pkl"), unsafe_allow_html=True)
    st.markdown(file_download_link("modelo_eolica_rf.pkl"), unsafe_allow_html=True)
    st.markdown(file_download_link("scaler.pkl"), unsafe_allow_html=True)

st.success("✅ Dashboard carregado — modelos treinados e previsões geradas.")
