import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
import requests
from datetime import datetime
import time

st.set_page_config(page_title="KarbnixMini | Diagnóstico AutoTech Circular", page_icon="🌍", layout="centered")

st.markdown("""
<style>
    .stApp { background-color: #FFFFFF; color: #0F172A; }
    h1, h2, h3, p, label { color: #0F172A !important; }
    div.stButton > button:first-child { background-color: #059669; color: #FFFFFF !important; border-radius: 8px; border: none; font-weight: bold; }
    div.stButton > button:hover { background-color: #047857; color: #FFFFFF !important; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def entrenar_modelos_karbnix():
    datos = [[0,0,1,2900,8],[0,0,2,4800,11],[0,0,3,6800,15],[0,1,1,2100,2],[0,1,2,3500,4],[0,1,3,5200,6],[0,2,1,3800,14],[0,2,2,6200,25],[0,2,3,9500,35],[0,3,1,4500,12],[0,3,2,7800,22],[0,3,3,12500,34],[0,4,1,4200,15],[0,4,2,7200,24],[0,4,3,11800,36],[1,0,1,4100,11],[1,0,2,6900,16],[1,0,3,9800,22],[1,1,1,3200,3],[1,1,2,5400,5],[1,1,3,8100,8],[1,2,1,5200,18],[1,2,2,8900,32],[1,2,3,13800,45],[1,3,1,6800,16],[1,3,2,11200,28],[1,3,3,17500,42],[1,4,1,6100,18],[1,4,2,10500,30],[1,4,3,16200,46],[2,0,1,5800,15],[2,0,2,9400,22],[2,0,3,13600,30],[2,1,1,4600,4],[2,1,2,7400,7],[2,1,3,11200,10],[2,2,1,7500,25],[2,2,2,12600,44],[2,2,3,19200,60],[2,3,1,9200,22],[2,3,2,15400,38],[2,3,3,23800,56],[2,4,1,8500,26],[2,4,2,14800,42],[2,4,3,22500,62]]
    df = pd.DataFrame(datos, columns=["cat", "zona", "sev", "precio", "peso"])
    X = df[["cat", "zona", "sev"]]
    modelo_precio = RandomForestRegressor(n_estimators=100, random_state=42).fit(X, df["precio"])
    modelo_peso = RandomForestRegressor(n_estimators=100, random_state=42).fit(X, df["peso"])
    return modelo_precio, modelo_peso

modelo_precio, modelo_peso = entrenar_modelos_karbnix()
SHEETS_URL = st.secrets.get("SHEETS_URL", "")
ADMIN_PASSWORD = st.secrets.get("ADMIN_PASSWORD", "")
def obtener_folios():
    if not SHEETS_URL:
        return []
    try:
        res = requests.get(SHEETS_URL, timeout=10)
        if res.status_code == 200:
            data = res.json()
            if isinstance(data, dict) and "data" in data:
                data = data["data"]
            if isinstance(data, list) and len(data) > 1 and isinstance(data[0], list):
                headers = [str(h).strip() for h in data[0]]
                return [dict(zip(headers, row)) for row in data[1:] if any(row)]
            elif isinstance(data, list) and len(data) > 0 and isinstance(data[0], dict):
                return data
    except Exception:
        pass
    return []
folios_actuales = obtener_folios()
reparados = [f for f in folios_actuales if str(f.get("Estado", "")).strip().lower() == "reparado"]
total_autos = len(reparados)
total_co2 = sum(float(f.get("CO2_kg", 0) or 0) for f in reparados)
total_residuos = sum(float(f.get("Residuos_kg", 0) or 0) for f in reparados)

st.title("🌍 KarbnixMini")
st.caption("Inteligencia Artificial de Economía Circular Automotriz • Jalisco, México")

with st.container(border=True):
    st.markdown("##### 🌱 Impacto Ambiental Real Verificado (Comunidad Karbnix)")
    c1, c2, c3 = st.columns(3)
    c1.metric("Vehículos Rescatados", f"{total_autos}")
    c2.metric("CO₂ Evitado (kg)", f"{total_co2:,.1f}")
    c3.metric("Residuos Evitados (kg)", f"{total_residuos:,.1f}")
    st.caption("Marcador anti-inflación: solo suma vehículos confirmados como reparados en talleres certificados.")

st.divider()
tab_cotizar, tab_admin = st.tabs(["🔧 Diagnóstico y Cotización", "🔐 Panel Admin (José)"])
with tab_cotizar:
    st.subheader("Cotiza la reparación y mide tu ahorro ecológico")
    with st.form("form_karbnix"):
        c1, c2 = st.columns(2)
        vehiculo = c1.text_input("Marca y Modelo", placeholder="Ej. Nissan Versa, Honda Civic")
        anio = c2.number_input("Año del Vehículo", min_value=1990, max_value=2027, value=2018, step=1)
        c3, c4 = st.columns(2)
        categoria = c3.selectbox("Categoría del Vehículo", ["Economico", "Sedan_Medio", "SUV_Pickup"])
        zona = c4.selectbox("Zona Principal del Daño", ["Facia/Defensa", "Faro/Iluminacion", "Puerta/Costado", "Radiador/Frente", "Suspension/Eje"])
        severidad = st.select_slider("Nivel de Severidad", options=[1, 2, 3], format_func=lambda x: {1: "1 - Leve", 2: "2 - Moderado", 3: "3 - Fuerte"}[x])
        detalles = st.text_area("Detalles adicionales del daño")
        foto = st.file_uploader("Foto del daño (Opcional)", type=["jpg", "jpeg", "png"])
        contacto = st.text_input("Tu WhatsApp o Correo", placeholder="Ej. 33 1234 5678")
        enviado = st.form_submit_button("Generar Diagnóstico y Folio Karbnix")

    if enviado:
        if not vehiculo.strip() or not contacto.strip():
            st.warning("Por favor ingresa Marca/Modelo y tu WhatsApp o correo.")
        else:
            map_cat = {"Economico": 0, "Sedan_Medio": 1, "SUV_Pickup": 2}
            map_zona = {"Facia/Defensa": 0, "Faro/Iluminacion": 1, "Puerta/Costado": 2, "Radiador/Frente": 3, "Suspension/Eje": 4}
            entrada = pd.DataFrame([[map_cat[categoria], map_zona[zona], severidad]], columns=["cat", "zona", "sev"])
            precio_est = float(modelo_precio.predict(entrada)[0])
            peso_res = float(modelo_peso.predict(entrada)[0])
            co2_ahorrado = round(peso_res * 6.8 + (severidad * 45.0), 1)
            res_ahorrado = round(peso_res, 1)
            p_min, p_max = int(precio_est * 0.90), int(precio_est * 1.12)

            if zona in ["Facia/Defensa", "Puerta/Costado", "Faro/Iluminacion"]:
                taller = "Taller Aliado — Zapopan Centro / Av. Patria (Hojalatería y Pintura)"
            elif zona == "Radiador/Frente":
                taller = "Taller Aliado — Guadalajara Minerva / Vallarta (Enfriamiento y Frente)"
            else:
                taller = "Taller Aliado — Periférico Sur / López Mateos (Suspensión y Chasis)"

            folio_id = f"KBX-{len(folios_actuales) + 1:03d}"
            payload = {
                "action": "create",
                "Folio": folio_id,
                "Fecha": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "Vehiculo": f"{vehiculo.strip()} ({anio}) - {categoria}",
                "Dano": f"{zona} [Sev {severidad}]: {detalles.strip()}",
                "Presupuesto_MXN": f"${p_min:,} - ${p_max:,} MXN",
                "CO2_kg": co2_ahorrado,
                "Residuos_kg": res_ahorrado,
                "Estado": "Cotizado",
                "Contacto": contacto.strip()
            }
            guardado_ok = False
            if SHEETS_URL:
                try:
                    resp = requests.post(SHEETS_URL, json=payload, timeout=12)
                    guardado_ok = (resp.status_code == 200)
                except Exception:
                    pass

            st.success(f"¡Diagnóstico completado! Tu Folio Único es: **{folio_id}**")
            with st.container(border=True):
                st.markdown(f"### 📋 Resumen del Folio {folio_id}")
                st.write(f"**Vehículo:** {vehiculo} ({anio}) • {categoria}")
                st.write(f"**Daño:** {zona} (Severidad {severidad}/3)")
                st.write(f"**Presupuesto Estimado en Jalisco:** **${p_min:,} - ${p_max:,} MXN**")
                st.write(f"**Taller Asignado:** {taller}")
                st.divider()
                m1, m2 = st.columns(2)
                m1.metric("CO₂ que evitarás emitir", f"{co2_ahorrado} kg")
                m2.metric("Residuos evitados", f"{res_ahorrado} kg")
                st.info("Se sumará al Marcador Global cuando el taller confirme tu reparación.")
            if guardado_ok:
                st.caption("✅ Folio sincronizado en la nube de Karbnix.")
            else:
                st.caption("⚠️ Revisa SHEETS_URL si no aparece en Google Sheets.")

with tab_admin:
    st.subheader("Verificación de Reparaciones (Nivel 2)")
    pwd = st.text_input("Contraseña de Administrador", type="password")
    if pwd:
        if pwd == ADMIN_PASSWORD:
            st.success("Acceso autorizado, José.")
            if not folios_actuales:
                st.info("Aún no hay folios registrados.")
            else:
                st.dataframe(pd.DataFrame(folios_actuales), use_container_width=True)
                pendientes = [f.get("Folio") for f in folios_actuales if str(f.get("Estado", "")).strip().lower() != "reparado"]
                if pendientes:
                    folio_sel = st.selectbox("Folio a verificar como Reparado:", pendientes)
                    if st.button("✅ Confirmar Reparación"):
                        try:
                            upd = requests.post(SHEETS_URL, json={"action": "update", "Folio": folio_sel, "Estado": "Reparado"}, timeout=12)
                            if upd.status_code == 200:
                                st.success(f"¡Folio {folio_sel} actualizado!")
                                time.sleep(1.5)
                                st.rerun()
                            else:
                                st.error("Error al actualizar en Google Sheets.")
                        except Exception as e:
                            st.error(f"Error de conexión: {e}")
                else:
                    st.info("Todos los folios ya están Reparados.")
        else:
            st.error("Contraseña incorrecta.")

