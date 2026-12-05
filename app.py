import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Consumo de combustible", page_icon="⛽")
st.title("⛽ Predicción del consumo de combustible")
st.write("Estima las **millas por galón (mpg)** de un auto a partir de su peso, aceleración y origen.")

@st.cache_resource
def cargar_modelo():
    return joblib.load("modelo_mpg_pipeline.joblib")

modelo = cargar_modelo()

col1, col2 = st.columns(2)
with col1:
    peso = st.slider("Peso (libras)", 1600, 5200, 3000, step=50)
    aceleracion = st.slider("Aceleración (segundos de 0 a 60 mph)", 8.0, 25.0, 15.0, step=0.5)
with col2:
    origen = st.selectbox("Origen", ["usa", "europe", "japan"])

if st.button("Predecir consumo"):
    auto = pd.DataFrame([{"weight": peso, "acceleration": aceleracion, "origin": origen}])
    mpg = float(modelo.predict(auto)[0])
    st.success(f"Consumo estimado: **{mpg:.1f} mpg**")
    c1, c2 = st.columns(2)
    c1.metric("Kilómetros por litro", f"{mpg * 0.425144:.1f} km/L")
    c2.metric("Litros por 100 km", f"{235.215 / mpg:.1f} L/100 km")
    st.caption("El modelo se entrenó con autos de la década de 1970 y comienzos de 1980: para autos más recientes la estimación es solo una referencia.")
