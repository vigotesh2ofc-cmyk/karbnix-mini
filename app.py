import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import requests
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
    .resultado-box {
        background-color: #F8FAFC;
        border-left: 5px solid #059669;
        padding: 15px;
        border-radius: 8px;
        margin-top: 15px;
        margin-bottom: 15px;
        color: #0F172A;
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
if not SHEETS_URL:
    st.warning("⚠️ Verifica que SHEETS_URL esté guardado en los Secrets de Streamlit.")
    st.stop()

def leer_folios():
    try:
        r = requests.get(SHEETS_URL, timeout=10)
        datos = r.json()
        if len(datos) > 1:
            return pd.DataFrame(datos[1:], columns=datos[0])
    except Exception:
        pass
    return pd.DataFrame(columns=["Folio", "Fecha", "Vehiculo", "Dano", "Presupuesto_MXN", "CO2_kg", "Residuos_kg", "Estado", "Contacto"])

df = leer_folios()
if len(df) > 0:
    df["CO2_kg"] = pd.to_numeric(df["CO2_kg"], errors="coerce").fillna(0)
    reparados = df[df["Estado"] == "Reparado"]
    total_autos = len(reparados)
    total_co2 = reparados["CO2_kg"].sum()
else:
    total_autos = 0
    total_co2 = 0.0

st.title("🌍 KarbnixMini")
st.caption("Motor de Inteligencia Artificial Propio • Economía Circular Automotriz en Jalisco")

st.markdown(f"""
    <div class="contador-discreto">
        🌱 <b>Impacto Ambiental Verificado Karbnix:</b> {total_autos} vehículos rescatados | 
        {total_co2:,.1f} kg de CO₂ evitados en Jalisco
    </div>
""", unsafe_allow_html=True)

tab_cliente, tab_admin = st.tabs(["🔧 Cotizar Diagnóstico", "🔐 Panel Admin (José)"])

with tab_cliente:
    with st.form("form_karbnix"):
        col1, col2 = st.columns(2)
        with col1:
            vehiculo = st.text_input("Marca y Modelo", placeholder="Ej. Nissan Versa / Mazda CX-5")
            gama = st.selectbox(
                "Categoría del Vehículo",
                options=["Economico", "Sedan_Medio", "SUV_Pickup"],
                format_func=lambda x: {
                    "Economico": "Auto Compacto / Económico (March, Versa, Aveo)",
                    "Sedan_Medio": "Sedán Mediano / Deportivo (Mazda 3, Jetta, Civic)",
                    "SUV_Pickup": "Camioneta SUV o Pickup (CR-V, Hilux, NP300)"
                }[x]
            )
        with col2:
            anio = st.number_input("Año", min_value=1980, max_value=2026, value=2019)
            zona = st.selectbox(
                "Zona Principal del Daño",
                options=["Facia/Defensa", "Faro/Iluminacion", "Puerta/Costado", "Radiador/Frente", "Suspension/Eje"],
                format_func=lambda x: {
                    "Facia/Defensa": "Facia / Defensa / Parachoques",
                    "Faro/Iluminacion": "Faros / Calaveras / Iluminación",
                    "Puerta/Costado": "Puerta / Salpicadera / Costado",
                    "Radiador/Frente": "Frente / Cofre / Radiador",
                    "Suspension/Eje": "Suspensión / Llantas / Eje"
                }[x]
            )

        sev = st.select_slider(
            "Nivel de Severidad del Golpe o Falla",
            options=[1, 2, 3],
            value=2,
            format_func=lambda x: {
                1: "1 - Leve (Raspón, abolladura menor o ajuste)",
                2: "2 - Medio (Pieza rota o reemplazo parcial)",
                3: "3 - Grave (Daño estructural o múltiples piezas)"
            }[x]
        )

        dano = st.text_area("Detalles adicionales del daño", placeholder="Ej. Golpe en la esquina delantera derecha, faro estrellado...")
        foto = st.file_uploader("Adjunta evidencia fotográfica para el taller (Opcional)", type=["jpg", "jpeg", "png"])
        contacto = st.text_input("Tu WhatsApp o Correo (para enviarte taller aliado en GDL/Zapopan)", placeholder="33 1234 5678")
        
        btn = st.form_submit_button("Calcular Presupuesto e Impacto con IA Karbnix")

    if btn:
        if not vehiculo:
            st.error("Por favor escribe la marca y modelo de tu vehículo.")
        else:
            with st.spinner("Ejecutando algoritmo predictivo de Karbnix..."):
                entrada_ia = pd.DataFrame([[gama, zona, sev, anio]], columns=["gama_auto", "zona_dano", "severidad", "anio"])
                costo_ia = modelo_precio.predict(entrada_ia)[0]
                kg_piezas_ia = modelo_peso.predict(entrada_ia)[0]
                
                co2_evitado = (kg_piezas_ia * 6.8) + 120
                residuos_evitados = kg_piezas_ia + 12
                
                recomendacion_taller = {
                    "Facia/Defensa": "Taller Certificado de Hojalatería y Plásticos Automotrices (Zona Zapopan / Periférico)",
                    "Faro/Iluminacion": "Centro Aliado de Óptica y Eléctrico Automotriz (Zona Guadalajara Centro / Av. México)",
                    "Puerta/Costado": "Taller Especializado en Laminado y Pintura Ecológica (Zona Zapopan / Patria)",
                    "Radiador/Frente": "Centro Integral de Colisión y Enfriamiento (Zona Guadalajara / López Mateos)",
                    "Suspension/Eje": "Taller Certificado de Alineación, Suspensión y Chasis (Zona ZMG)"
                }[zona]

                folio = f"KBX-{len(df) + 1:03d}"
                descripcion_completa = f"[{zona} - Nivel {sev}] {dano}" if dano else f"[{zona} - Nivel {sev}]"
                
                payload = {
                    "accion": "nuevo",
                    "Folio": folio,
                    "Fecha": datetime.now().strftime("%Y-%m-%d %H:%M"),
                    "Vehiculo": f"{vehiculo} {anio}",
                    "Dano": descripcion_completa,
                    "Presupuesto_MXN": round(costo_ia, 2),
                    "CO2_kg": round(co2_evitado, 1),
                    "Residuos_kg": round(residuos_evitados, 1),
                    "Contacto": contacto if contacto else "Sin contacto"
                }
                
                try:
                    requests.post(SHEETS_URL, json=payload, timeout=10)
                    guardado_ok = True
                except Exception:
                    guardado_ok = False

                st.success(f"✅ ¡Diagnóstico completado! Tu Folio Único es: **{folio}** (Estado: Cotizado - Nivel 1)")
                
                st.markdown(f"""
                    <div class="resultado-box">
                        <h4>📊 Resultados de tu Análisis KarbnixMini</h4>
                        <p><b>🚗 Vehículo:</b> {vehiculo} ({anio}) — Categoría: <i>{gama}</i></p>
                        <p><b>💰 Presupuesto Estimado en Jalisco:</b> <span style="color:#059669; font-size:1.2rem; font-weight:bold;">${costo_ia:,.2f} MXN</span><br>
                        <small><i>*Incluye rescate/reparación con piezas seminuevas certificadas y mano de obra en la ZMG.</i></small></p>
                        <p><b>🏭 Taller Aliado Sugerido:</b> {recomendacion_taller}</p>
                        <p><b>🌱 Simulación de Impacto Ambiental (Nivel 1):</b><br>
