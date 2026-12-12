import streamlit as st
from google import genai
from PIL import Image
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import requests
import json
import os
from datetime import datetime

st.set_page_config(page_title="KarbnixMini | IA AutoTech", page_icon="🌍", layout="centered")

st.markdown("""
    <style>
    .stApp { background-color: #FFFFFF; color: #0F172A; }
    h1, h2, h3, p, label { color: #0F172A !important; }
    .stButton>button {
        background-color: #059669 !important;
        color: #FFFFFF !important;
        border-radius: 8px;
        border: none;
        font-weight: bold;
        width: 100%;
    }
    .contador-discreto {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        padding: 10px 15px;
        border-radius: 8px;
        font-size: 0.85rem;
        color: #0F172A;
        text-align: center;
        margin-bottom: 20px;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def entrenar_ia_karbnix():
    datos_jalisco = [
        ["Economico", "Facia/Defensa", 1, 2015, 3200, 8],
        ["Economico", "Facia/Defensa", 2, 2018, 6500, 14],
        ["Economico", "Faro/Iluminacion", 2, 2019, 4800, 4],
        ["Economico", "Puerta/Costado", 2, 2016, 8500, 22],
        ["Economico", "Puerta/Costado", 3, 2014, 14000, 35],
        ["Economico", "Radiador/Frente", 3, 2017, 16500, 28],
        ["Sedan_Medio", "Facia/Defensa", 1, 2020, 5500, 10],
        ["Sedan_Medio", "Facia/Defensa", 2, 2021, 11000, 16],
        ["Sedan_Medio", "Faro/Iluminacion", 2, 2022, 9500, 5],
        ["Sedan_Medio", "Puerta/Costado", 2, 2019, 13500, 26],
        ["Sedan_Medio", "Radiador/Frente", 3, 2020, 24000, 32],
        ["SUV_Pickup", "Facia/Defensa", 1, 2018, 6800, 15],
        ["SUV_Pickup", "Facia/Defensa", 2, 2020, 14500, 24],
        ["SUV_Pickup", "Puerta/Costado", 2, 2017, 16000, 34],
        ["SUV_Pickup", "Puerta/Costado", 3, 2019, 26500, 48],
        ["SUV_Pickup", "Radiador/Frente", 3, 2021, 32000, 42],
        ["SUV_Pickup", "Suspension/Eje", 3, 2016, 22000, 55],
        ["Economico", "Suspension/Eje", 2, 2015, 9500, 30],
        ["Sedan_Medio", "Suspension/Eje", 3, 2018, 18500, 40],
    ]
    df_train = pd.DataFrame(datos_jalisco, columns=["gama_auto", "zona_dano", "severidad", "anio", "costo_mxn", "peso_piezas_kg"])
    X = df_train[["gama_auto", "zona_dano", "severidad", "anio"]]
    prep = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["gama_auto", "zona_dano"]),
            ("num", "passthrough", ["severidad", "anio"])
        ]
    )
    m_precio = Pipeline(steps=[("prep", prep), ("regressor", RandomForestRegressor(n_estimators=100, random_state=42))])
    m_peso = Pipeline(steps=[("prep", prep), ("regressor", RandomForestRegressor(n_estimators=100, random_state=42))])
    m_precio.fit(X, df_train["costo_mxn"])
    m_peso.fit(X, df_train["peso_piezas_kg"])
    return m_precio, m_peso

modelo_precio, modelo_peso = entrenar_ia_karbnix()

SHEETS_URL = st.secrets.get("SHEETS_URL", "")
api_key = st.secrets.get("GEMINI_API_KEY", "")

if not api_key or not SHEETS_URL:
    st.warning("⚠️ Verifica que GEMINI_API_KEY y SHEETS_URL estén en los Secrets de Streamlit.")
    st.stop()

os.environ["GEMINI_API_KEY"] = api_key
client = genai.Client()

def leer_folios():
    try:
        r = requests.get(SHEETS_URL, timeout=10)
        datos = r.json()
        if len(datos) > 1:
            return pd.DataFrame(datos[1:], columns=datos[0])
    except:
        pass
    return pd.DataFrame(columns=["Folio", "Fecha", "Vehiculo", "Dano", "Presupuesto_MXN", "CO2_kg", "Residuos_kg", "Estado", "Contacto"])

df = leer_folios()
if len(df) > 0:
    df["CO2_kg"] = pd.to_numeric(df["CO2_kg"], errors="coerce").fillna(0)
    reparados = df[df["Estado"] == "Reparado"]
    total_autos = len(reparados)
    total_co2 = reparados["CO2_kg"].sum()
else:
    total_autos, total_co2 = 0, 0

st.title("🌍 KarbnixMini")
st.caption("Inteligencia Artificial Propia de Economía Circular Automotriz • Jalisco, México")

st.markdown(f"""
    <div class="contador-discreto">
        🌱 <b>Impacto Ambiental Verificado Karbnix:</b> {total_autos} vehículos rescatados | 
        {total_co2:,.1f} kg de CO₂ evitados en Jalisco
    </div>
""", unsafe_allow_html=True)

tab_cliente, tab_admin = st.tabs(["🔧 Diagnóstico Inteligente", "🔐 Panel Admin (José)"])

with tab_cliente:
    with st.form("form_karbnix"):
        col1, col2 = st.columns(2)
        with col1:
            vehiculo = st.text_input("Marca y Modelo", placeholder="Ej. Nissan Versa / Mazda CX-5")
        with col2:
            anio = st.number_input("Año", min_value=1980, max_value=2026, value=2019)
        dano = st.text_area("Describe el golpe o falla", placeholder="Ej. Choque en la defensa delantera y faro derecho roto...")
        foto = st.file_uploader("Sube una foto del daño (Opcional)", type=["jpg", "jpeg", "png"])
        contacto = st.text_input("Tu WhatsApp o Correo", placeholder="33 1234 5678")
        btn = st.form_submit_button("Analizar con IA Karbnix")

    if btn:
        if not vehiculo or not dano:
            st.error("Ingresa al menos el modelo del vehículo y la descripción del daño.")
        else:
            with st.spinner("Analizando daño con Gemini y calculando costos con IA Karbnix..."):
                prompt_extractor = f"""
                Analiza este vehículo ({vehiculo}, año {anio}) y su daño: "{dano}".
                Clasifícalo estrictamente en estas categorías:
                - gama_auto: elige SOLO UNO entre ["Economico", "Sedan_Medio", "SUV_Pickup"]
                - zona_dano: elige SOLO UNO entre ["Facia/Defensa", "Faro/Iluminacion", "Puerta/Costado", "Radiador/Frente", "Suspension/Eje"]
                - severidad: elige SOLO UN NÚMERO entre 1 (leve), 2 (medio), 3 (grave)
                Responde ÚNICAMENTE un JSON válido sin texto extra:
                {{"gama_auto": "Economico", "zona_dano": "Facia/Defensa", "severidad": 2}}
                """
                contenido_ext = [prompt_extractor]
                if foto:
                    contenido_ext.append(Image.open(foto))
                res_ext = client.models.generate_content(model="gemini-2.5-flash", contents=contenido_ext)
                try:
                    limpio = res_ext.text.replace("```json", "").replace("```", "").strip()
                    datos_clasificados = json.loads(limpio)
                    gama = datos_clasificados.get("gama_auto", "Sedan_Medio")
                    zona = datos_clasificados.get("zona_dano", "Facia/Defensa")
                    sev = int(datos_clasificados.get("severidad", 2))
                except:
                    gama, zona, sev = "Sedan_Medio", "Facia/Defensa", 2

                entrada_ia = pd.DataFrame([[gama, zona, sev, anio]], columns=["gama_auto", "zona_dano", "severidad", "anio"])
                costo_ia = modelo_precio.predict(entrada_ia)[0]
                kg_piezas_ia = modelo_peso.predict(entrada_ia)[0]
                co2_evitado = (kg_piezas_ia * 6.8) + 120
                residuos_evitados = kg_piezas_ia + 12

                prompt_final = f"""
                Eres KarbnixMini, guía de economía circular automotriz en Guadalajara/Zapopan, Jalisco.
                Redacta el diagnóstico oficial basado en los cálculos exactos de nuestro algoritmo propietario:
                - Vehículo: {vehiculo} ({anio}) | Categoría: {gama}
                - Daño: {dano} (Zona: {zona}, Severidad: {sev}/3)
                - Presupuesto calculado por IA Karbnix: ${costo_ia:,.2f} MXN
                - Impacto Ambiental evitado (Simulación Nivel 1): {co2_evitado:,.1f} kg de CO2 y {residuos_evitados:,.1f} kg de residuos tóxicos.
                Estructura en 3 puntos breves:
                1. **Piezas a rescatar/reparar** (economía circular y piezas seminuevas).
                2. **Presupuesto Estimado en Jalisco**: ${costo_ia:,.2f} MXN (piezas + mano de obra en taller certificado de GDL/Zapopan).
                3. **Tu Impacto Ambiental (Nivel 1)**: {co2_evitado:,.1f} kg de CO2 y {residuos_evitados:,.1f} kg de desechos evitados.
                """
                res_final = client.models.generate_content(model="gemini-2.5-flash", contents=prompt_final)

                folio = f"KBX-{len(df) + 1:03d}"
                payload = {
                    "accion": "nuevo",
                    "Folio": folio,
                    "Fecha": datetime.now().strftime("%Y-%m-%d %H:%M"),
                    "Vehiculo": f"{vehiculo} {anio}",
                    "Dano": dano,
                    "Presupuesto_MXN": round(costo_ia, 2),
                    "CO2_kg": round(co2_evitado, 1),
                    "Residuos_kg": round(residuos_evitados, 1),
                    "Contacto": contacto
                }
                requests.post(SHEETS_URL, json=payload, timeout=10)

                st.success(f"✅ Folio Generado: **{folio}** (Guardado en la nube - Nivel 1)")
                st.markdown(res_final.text)
                st.info("📌 *Este impacto es una simulación (Nivel 1). Se sumará al Contador Global Verificado de Karbnix cuando el taller certificado confirme la entrega.*")

with tab_admin:
    st.subheader("Validación de Impacto Real (Nivel 2)")
    pwd = st.text_input("Contraseña de Administrador", type="password")
    if pwd == st.secrets.get("ADMIN_PASSWORD", "karbnix2026"):
        st.dataframe(df, use_container_width=True)
        if len(df) > 0:
            f_sel = st.selectbox("Selecciona Folio:", df["Folio"].tolist())
            est_sel = st.selectbox("Cambiar Estado a:", ["Cotizado", "En Taller", "Reparado"])
            if st.button("Actualizar Estado en Google Sheets"):

        color: #0F172A;
        text-align: center;
        margin-bottom: 20px;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def entrenar_ia_karbnix():
    datos_jalisco = [
        ["Economico", "Facia/Defensa", 1, 2015, 3200, 8],
        ["Economico", "Facia/Defensa", 2, 2018, 6500, 14],
        ["Economico", "Faro/Iluminacion", 2, 2019, 4800, 4],
        ["Economico", "Puerta/Costado", 2, 2016, 8500, 22],
        ["Economico", "Puerta/Costado", 3, 2014, 14000, 35],
        ["Economico", "Radiador/Frente", 3, 2017, 16500, 28],
        ["Sedan_Medio", "Facia/Defensa", 1, 2020, 5500, 10],
        ["Sedan_Medio", "Facia/Defensa", 2, 2021, 11000, 16],
        ["Sedan_Medio", "Faro/Iluminacion", 2, 2022, 9500, 5],
        ["Sedan_Medio", "Puerta/Costado", 2, 2019, 13500, 26],
        ["Sedan_Medio", "Radiador/Frente", 3, 2020, 24000, 32],
        ["SUV_Pickup", "Facia/Defensa", 1, 2018, 6800, 15],
        ["SUV_Pickup", "Facia/Defensa", 2, 2020, 14500, 24],
        ["SUV_Pickup", "Puerta/Costado", 2, 2017, 16000, 34],
        ["SUV_Pickup", "Puerta/Costado", 3, 2019, 26500, 48],
        ["SUV_Pickup", "Radiador/Frente", 3, 2021, 32000, 42],
        ["SUV_Pickup", "Suspension/Eje", 3, 2016, 22000, 55],
        ["Economico", "Suspension/Eje", 2, 2015, 9500, 30],
        ["Sedan_Medio", "Suspension/Eje", 3, 2018, 18500, 40],
    ]
    df_train = pd.DataFrame(datos_jalisco, columns=["gama_auto", "zona_dano", "severidad", "anio", "costo_mxn", "peso_piezas_kg"])
    X = df_train[["gama_auto", "zona_dano", "severidad", "anio"]]
    prep = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["gama_auto", "zona_dano"]),
            ("num", "passthrough", ["severidad", "anio"])
        ]
    )
    m_precio = Pipeline(steps=[("prep", prep), ("regressor", RandomForestRegressor(n_estimators=100, random_state=42))])
    m_peso = Pipeline(steps=[("prep", prep), ("regressor", RandomForestRegressor(n_estimators=100, random_state=42))])
    m_precio.fit(X, df_train["costo_mxn"])
    m_peso.fit(X, df_train["peso_piezas_kg"])
    return m_precio, m_peso

modelo_precio, modelo_peso = entrenar_ia_karbnix()

SHEETS_URL = st.secrets.get("SHEETS_URL", "")
api_key = st.secrets.get("GEMINI_API_KEY", "")

if not api_key or not SHEETS_URL:
    st.warning("⚠️ Verifica que GEMINI_API_KEY y SHEETS_URL estén en los Secrets de Streamlit.")
    st.stop()

def leer_folios():
    try:
        r = requests.get(SHEETS_URL, timeout=10)
        datos = r.json()
        if len(datos) > 1:
            return pd.DataFrame(datos[1:], columns=datos[0])
    except:
        pass
    return pd.DataFrame(columns=["Folio", "Fecha", "Vehiculo", "Dano", "Presupuesto_MXN", "CO2_kg", "Residuos_kg", "Estado", "Contacto"])

df = leer_folios()
if len(df) > 0:
    df["CO2_kg"] = pd.to_numeric(df["CO2_kg"], errors="coerce").fillna(0)
    reparados = df[df["Estado"] == "Reparado"]
    total_autos = len(reparados)
    total_co2 = reparados["CO2_kg"].sum()
else:
    total_autos, total_co2 = 0, 0

st.title("🌍 KarbnixMini")
st.caption("Inteligencia Artificial Propia de Economía Circular Automotriz • Jalisco, México")

st.markdown(f"""
    <div class="contador-discreto">
        🌱 <b>Impacto Ambiental Verificado Karbnix:</b> {total_autos} vehículos rescatados | 
        {total_co2:,.1f} kg de CO₂ evitados en Jalisco
    </div>
""", unsafe_allow_html=True)

client = genai.Client(api_key=api_key)
tab_cliente, tab_admin = st.tabs(["🔧 Diagnóstico Inteligente", "🔐 Panel Admin (José)"])

with tab_cliente:
    with st.form("form_karbnix"):
        col1, col2 = st.columns(2)
        with col1:
            vehiculo = st.text_input("Marca y Modelo", placeholder="Ej. Nissan Versa / Mazda CX-5")
        with col2:
            anio = st.number_input("Año", min_value=1980, max_value=2026, value=2019)
        dano = st.text_area("Describe el golpe o falla", placeholder="Ej. Choque en la defensa delantera y faro derecho roto...")
        foto = st.file_uploader("Sube una foto del daño (Opcional)", type=["jpg", "jpeg", "png"])
        contacto = st.text_input("Tu WhatsApp o Correo", placeholder="33 1234 5678")
        btn = st.form_submit_button("Analizar con IA Karbnix")

    if btn:
        if not vehiculo or not dano:
            st.error("Ingresa al menos el modelo del vehículo y la descripción del daño.")
        else:
            with st.spinner("Analizando daño con Gemini y calculando costos con IA Karbnix..."):
                prompt_extractor = f"""
                Analiza este vehículo ({vehiculo}, año {anio}) y su daño: "{dano}".
                Clasifícalo estrictamente en estas categorías:
                - gama_auto: elige SOLO UNO entre ["Economico", "Sedan_Medio", "SUV_Pickup"]
                - zona_dano: elige SOLO UNO entre ["Facia/Defensa", "Faro/Iluminacion", "Puerta/Costado", "Radiador/Frente", "Suspension/Eje"]
                - severidad: elige SOLO UN NÚMERO entre 1 (leve), 2 (medio), 3 (grave)
                Responde ÚNICAMENTE un JSON válido sin texto extra:
                {{"gama_auto": "Economico", "zona_dano": "Facia/Defensa", "severidad": 2}}
                """
                contenido_ext = [prompt_extractor]
                if foto:
                    contenido_ext.append(Image.open(foto))
                res_ext = client.models.generate_content(model="gemini-2.5-flash", contents=contenido_ext)
                try:
                    limpio = res_ext.text.replace("```json", "").replace("```", "").strip()
                    datos_clasificados = json.loads(limpio)
                    gama = datos_clasificados.get("gama_auto", "Sedan_Medio")
                    zona = datos_clasificados.get("zona_dano", "Facia/Defensa")
                    sev = int(datos_clasificados.get("severidad", 2))
                except:
                    gama, zona, sev = "Sedan_Medio", "Facia/Defensa", 2

                entrada_ia = pd.DataFrame([[gama, zona, sev, anio]], columns=["gama_auto", "zona_dano", "severidad", "anio"])
                costo_ia = modelo_precio.predict(entrada_ia)[0]
                kg_piezas_ia = modelo_peso.predict(entrada_ia)[0]
                co2_evitado = (kg_piezas_ia * 6.8) + 120
                residuos_evitados = kg_piezas_ia + 12

                prompt_final = f"""
                Eres KarbnixMini, guía de economía circular automotriz en Guadalajara/Zapopan, Jalisco.
                Redacta el diagnóstico oficial basado en los cálculos exactos de nuestro algoritmo propietario:
                - Vehículo: {vehiculo} ({anio}) | Categoría: {gama}
                - Daño: {dano} (Zona: {zona}, Severidad: {sev}/3)
                - Presupuesto calculado por IA Karbnix: ${costo_ia:,.2f} MXN
                - Impacto Ambiental evitado (Simulación Nivel 1): {co2_evitado:,.1f} kg de CO2 y {residuos_evitados:,.1f} kg de residuos tóxicos.
                Estructura en 3 puntos breves:
                1. **Piezas a rescatar/reparar** (economía circular y piezas seminuevas).
                2. **Presupuesto Estimado en Jalisco**: ${costo_ia:,.2f} MXN (piezas + mano de obra en taller certificado de GDL/Zapopan).
                3. **Tu Impacto Ambiental (Nivel 1)**: {co2_evitado:,.1f} kg de CO2 y {residuos_evitados:,.1f} kg de desechos evitados.
                """
                res_final = client.models.generate_content(model="gemini-2.5-flash", contents=prompt_final)

                folio = f"KBX-{len(df) + 1:03d}"
                payload = {
                    "accion": "nuevo",
                    "Folio": folio,
                    "Fecha": datetime.now().strftime("%Y-%m-%d %H:%M"),
                    "Vehiculo": f"{vehiculo} {anio}",
                    "Dano": dano,
                    "Presupuesto_MXN": round(costo_ia, 2),
                    "CO2_kg": round(co2_evitado, 1),
                    "Residuos_kg": round(residuos_evitados, 1),
                    "Contacto": contacto
                }
                requests.post(SHEETS_URL, json=payload, timeout=10)

                st.success(f"✅ Folio Generado: **{folio}** (Guardado en la nube - Nivel 1)")
                st.markdown(res_final.text)
                st.info("📌 *Este impacto es una simulación (Nivel 1). Se sumará al Contador Global Verificado de Karbnix cuando el taller certificado confirme la entrega.*")

with tab_admin:
    st.subheader("Validación de Impacto Real (Nivel 2)")
    pwd = st.text_input("Contraseña de Administrador", type="password")
    if pwd == st.secrets.get("ADMIN_PASSWORD", "karbnix2026"):
        st.dataframe(df, use_container_width=True)
        if len(df) > 0:
            f_sel = st.selectbox("Selecciona Folio:", df["Folio"].tolist())
            est_sel = st.selectbox("Cambiar Estado a:", ["Cotizado", "En Taller", "Reparado"])
            if st.button("Actualizar Estado en Google Sheets"):
                requests.post(SHEETS_URL, json={"accion": "actualizar", "Folio": f_sel, "Estado": est_sel}, timeout=10)
