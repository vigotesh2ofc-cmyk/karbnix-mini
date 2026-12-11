import streamlit as st
from google import genai
from PIL import Image
import pandas as pd
import joblib
import json
import os
from datetime import datetime

# 1. CONFIGURACIÓN E IDENTIDAD VISUAL KARBNIX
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

# 2. CARGAR TU PROPIA INTELIGENCIA ARTIFICIAL (.pkl)
@st.cache_resource
def cargar_modelos_karbnix():
    m_precio = joblib.load("karbnix_modelo_precio.pkl")
    m_peso = joblib.load("karbnix_modelo_peso.pkl")
    return m_precio, m_peso

modelo_precio, modelo_peso = cargar_modelos_karbnix()

# 3. BASE DE DATOS DE FOLIOS (SISTEMA ANTI-INFLACIÓN 2 NIVELES)
DB_FILE = "folios_karbnix.csv"
if not os.path.exists(DB_FILE):
    pd.DataFrame(columns=[
        "Folio", "Fecha", "Vehiculo", "Dano", "Presupuesto_MXN", 
        "CO2_kg", "Residuos_kg", "Estado", "Contacto"
    ]).to_csv(DB_FILE, index=False)

df = pd.read_csv(DB_FILE)

# Nivel 2: Contador Global Verificado (Solo vehículos con estado "Reparado")
reparados = df[df["Estado"] == "Reparado"]
total_autos = len(reparados)
total_co2 = reparados["CO2_kg"].sum() if total_autos > 0 else 0

st.title("🌍 KarbnixMini")
st.caption("Inteligencia Artificial Propia de Economía Circular Automotriz • Jalisco, México")

st.markdown(f"""
    <div class="contador-discreto">
        🌱 <b>Impacto Ambiental Verificado Karbnix:</b> {total_autos} vehículos rescatados | 
        {total_co2:,.1f} kg de CO₂ evitados en Jalisco
    </div>
""", unsafe_allow_html=True)

# 4. CONEXIÓN CON GEMINI (OJOS Y BOCA DE KARBNIXMINI)
api_key = st.secrets.get("GEMINI_API_KEY", "")
if not api_key:
    st.warning("⚠️ Falta configurar la GEMINI_API_KEY en Streamlit.")
    st.stop()

client = genai.Client(api_key=api_key)

# 5. INTERFAZ DE USUARIO Y PANEL ADMIN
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
            with st.spinner("Paso 1: Gemini analizando daño... Paso 2: Algoritmo propio de Karbnix calculando costos e impacto..."):
                # PASO A: Gemini extrae los parámetros técnicos para alimentar tu modelo propio
                prompt_extractor = f"""
                Analiza este vehículo ({vehiculo}, año {anio}) y su daño: "{dano}".
                Clasifícalo estrictamente en estas categorías para nuestro modelo matemático:
                - gama_auto: elige SOLO UNO entre ["Economico", "Sedan_Medio", "SUV_Pickup"]
                - zona_dano: elige SOLO UNO entre ["Facia/Defensa", "Faro/Iluminacion", "Puerta/Costado", "Radiador/Frente", "Suspension/Eje"]
                - severidad: elige SOLO UN NÚMERO entre 1 (leve/raspon), 2 (medio/pieza rota), 3 (grave/estructural)
                
                Responde ÚNICAMENTE un JSON válido sin texto extra, ejemplo:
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

                # PASO B: TU MODELO PROPIO (.pkl) HACE LOS CÁLCULOS REALES
                entrada_ia = pd.DataFrame([[gama, zona, sev, anio]], columns=["gama_auto", "zona_dano", "severidad", "anio"])
                costo_ia = modelo_precio.predict(entrada_ia)[0]
                kg_piezas_ia = modelo_peso.predict(entrada_ia)[0]
                
                # Fórmula propia de Economía Circular Karbnix
                co2_evitado = (kg_piezas_ia * 6.8) + 120
                residuos_evitados = kg_piezas_ia + 12
                
                # PASO C: Gemini redacta el reporte profesional usando los números exactos de tu IA
                prompt_final = f"""
                Eres KarbnixMini, guía amigable de economía circular automotriz en Guadalajara/Zapopan, Jalisco.
                Redacta el diagnóstico oficial para el cliente basado en los cálculos exactos de nuestro algoritmo propietario:
                - Vehículo: {vehiculo} ({anio}) | Categoría detectada: {gama}
                - Daño reportado: {dano} (Zona: {zona}, Severidad: {sev}/3)
                - Presupuesto estimado calculado por IA Karbnix: ${costo_ia:,.2f} MXN
                - Impacto Ambiental evitado (Simulación Nivel 1): {co2_evitado:,.1f} kg de CO2 y {residuos_evitados:,.1f} kg de residuos tóxicos.
                
                Estructura la respuesta en 3 puntos breves y claros:
                1. **Piezas a rescatar/reparar** (enfocado en economía circular y piezas seminuevas).
                2. **Presupuesto Estimado en Jalisco**: Muestra la cifra de ${costo_ia:,.2f} MXN explicando que incluye mano de obra en taller certificado de Guadalajara/Zapopan.
                3. **Tu Impacto Ambiental (Nivel 1)**: Felicítalo por evitar {co2_evitado:,.1f} kg de CO2 y {residuos_evitados:,.1f} kg de desechos automotrices.
                """
                res_final = client.models.generate_content(model="gemini-2.5-flash", contents=prompt_final)
                
                # Guardar Folio en Nivel 1 ("Cotizado")
                folio = f"KBX-{len(df) + 1:03d}"
                nuevo_reg = pd.DataFrame([{
                    "Folio": folio,
                    "Fecha": datetime.now().strftime("%Y-%m-%d %H:%M"),
                    "Vehiculo": f"{vehiculo} {anio}",
                    "Dano": dano,
                    "Presupuesto_MXN": round(costo_ia, 2),
                    "CO2_kg": round(co2_evitado, 1),
                    "Residuos_kg": round(residuos_evitados, 1),
                    "Estado": "Cotizado",
                    "Contacto": contacto
                }])
                df = pd.concat([df, nuevo_reg], ignore_index=True)
                df.to_csv(DB_FILE, index=False)
                
                st.success(f"✅ Folio Generado: **{folio}** (Estado: Cotizado - Nivel 1)")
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
            if st.button("Actualizar Estado"):
                df.loc[df["Folio"] == f_sel, "Estado"] = est_sel
                df.to_csv(DB_FILE, index=False)
                st.success(f"Folio {f_sel} actualizado a '{est_sel}'.")
    elif pwd:
        st.error("Contraseña incorrecta.")
