import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
import requests
from datetime import datetime
import time

# 1. CONFIGURACIÓN DE PÁGINA Y ESTILOS OFICIALES KARBNIX
st.set_page_config(
    page_title="KarbnixMini | Diagnóstico AutoTech Circular",
    page_icon="🌍",
    layout="centered"
)

st.markdown("""
<style>
    .stApp {
        background-color: #FFFFFF;
        color: #0F172A;
    }
    h1, h2, h3, p, label {
        color: #0F172A !important;
    }
    div.stButton > button:first-child {
        background-color: #059669;
        color: #FFFFFF !important;
        border-radius: 8px;
        border: none;
        font-weight: bold;
        padding: 0.6rem 1.2rem;
    }
    div.stButton > button:hover {
        background-color: #047857;
        color: #FFFFFF !important;
    }
</style>
""", unsafe_allow_html=True)

# 2. ENTRENAMIENTO DEL MODELO PROPIO EN MEMORIA (SIN DEPENDENCIAS EXTERNAS)
@st.cache_resource
def entrenar_modelos_karbnix():
    # Dataset calibrado de reparaciones automotrices en Jalisco (MXN y kg de piezas)
    # Categorías: 0=Economico, 1=Sedan_Medio, 2=SUV_Pickup
    # Zonas: 0=Facia/Defensa, 1=Faro/Iluminacion, 2=Puerta/Costado, 3=Radiador/Frente, 4=Suspension/Eje
    datos = [
        # cat, zona, sev, precio_mxn, peso_kg,  ,  [0, 0, 3, 6800, 15],
,  ,  ,
 ,  [0, 2, 2, 6200, 25], ,
 ,  [0, 3, 2, 7800, 22], ,
 ,  [0, 4, 2, 7200, 24], ,

,  [1, 0, 2, 6900, 16], ,
 ,  ,  ,
 ,  [1, 2, 2, 8900, 32], ,
 ,  [1, 3, 2, 11200, 28], [1, 3, 3, 17500, 42],
,  [1, 4, 2, 10500, 30], [1, 4, 3, 16200, 46],
,  [2, 0, 2, 9400, 22], ,
 ,  ,  ,
 ,  [2, 2, 2, 12600, 44], [2, 2, 3, 19200, 60],
,  [2, 3, 2, 15400, 38], [2, 3, 3, 23800, 56],
,  [2, 4, 2, 14800, 42], [2, 4, 3, 22500, 62],
    ]
    df = pd.DataFrame(datos, columns=["cat", "zona", "sev", "precio", "peso"])
    X = df[["cat", "zona", "sev"]]
    
    modelo_precio = RandomForestRegressor(n_estimators=100, random_state=42)
    modelo_precio.fit(X, df["precio"])
    
    modelo_peso = RandomForestRegressor(n_estimators=100, random_state=42)
    modelo_peso.fit(X, df["peso"])
    
    return modelo_precio, modelo_peso

modelo_precio, modelo_peso = entrenar_modelos_karbnix()

# 3. CONEXIÓN A GOOGLE SHEETS (LECTURA NIVEL 2 - IMPACTO REAL VERIFICADO)
SHEETS_URL = st.secrets.get("SHEETS_URL", "")
ADMIN_PASSWORD = st.secrets.get("ADMIN_PASSWORD", "")

def obtener_folios():
    if not SHEETS_URL:
        return []
    try:
        res = requests.get(SHEETS_URL, timeout=10)
        if res.status_code == 200:
            data = res.json()
            if isinstance(data, list):
                return data
            elif isinstance(data, dict) and "data" in data:
                return data["data"]
    except Exception:
        pass
    return []

folios_actuales = obtener_folios()

# Filtrar estrictamente los folios con estado "Reparado" (Nivel 2)
reparados = [f for f in folios_actuales if str(f.get("Estado", "")).strip().lower() == "reparado"]
total_autos_rescatados = len(reparados)
total_co2_evitado = sum(float(f.get("CO2_kg", 0) or 0) for f in reparados)
total_residuos_evitados = sum(float(f.get("Residuos_kg", 0) or 0) for f in reparados)

# 4. ENCABEZADO Y MARCADOR GLOBAL VERIFICADO (NIVEL 2)
st.title("🌍 KarbnixMini")
st.caption("Inteligencia Artificial de Economía Circular Automotriz • Jalisco, México")

with st.container(border=True):
    st.markdown("##### 🌱 Impacto Ambiental Real Verificado (Comunidad Karbnix)")
    col1, col2, col3 = st.columns(3)
    col1.metric("Vehículos Rescatados", f"{total_autos_rescatados}")
    col2.metric("CO₂ Evitado (kg)", f"{total_co2_evitado:,.1f}")
    col3.metric("Residuos Evitados (kg)", f"{total_residuos_evitados:,.1f}")
    st.caption("Marcador anti-inflación: solo suma vehículos confirmados como reparados en talleres certificados.")

st.divider()

# 5. PESTAÑAS PRINCIPALES
tab_cotizar, tab_admin = st.tabs(["🔧 Diagnóstico y Cotización", "🔐 Panel Admin (José)"])

with tab_cotizar:
    st.subheader("Cotiza la reparación y mide tu ahorro ecológico")
    
    with st.form("form_karbnix"):
        c1, c2 = st.columns(2)
        vehiculo = c1.text_input("Marca y Modelo", placeholder="Ej. Nissan Versa, Honda Civic, Mazda CX-5")
        anio = c2.number_input("Año del Vehículo", min_value=1990, max_value=2027, value=2018, step=1)
        
        c3, c4 = st.columns(2)
        categoria = c3.selectbox("Categoría del Vehículo", ["Economico", "Sedan_Medio", "SUV_Pickup"])
        zona = c4.selectbox("Zona Principal del Daño", [
            "Facia/Defensa",
            "Faro/Iluminacion",
            "Puerta/Costado",
            "Radiador/Frente",
            "Suspension/Eje"
        ])
        
        severidad = st.select_slider(
            "Nivel de Severidad del Daño",
            options=[1, 2, 3],
            format_func=lambda x: {1: "1 - Leve (estético/superficial)", 2: "2 - Moderado (pieza afectada)", 3: "3 - Fuerte (reemplazo/ajuste mayor)"}[x]
        )
        
        detalles = st.text_area("Detalles adicionales del daño", placeholder="Describe brevemente qué ocurrió o qué piezas notas dañadas...")
        foto = st.file_uploader("Foto del daño (Opcional)", type=["jpg", "jpeg", "png"])
        contacto = st.text_input("Tu WhatsApp o Correo para enviarte el pase de taller", placeholder="Ej. 33 1234 5678 o tu@correo.com")
        
        enviado = st.form_submit_button("Generar Diagnóstico y Folio Karbnix")

    if enviado:
        if not vehiculo.strip() or not contacto.strip():
            st.warning("Por favor ingresa al menos la Marca/Modelo de tu vehículo y tu WhatsApp o correo.")
        else:
            map_cat = {"Economico": 0, "Sedan_Medio": 1, "SUV_Pickup": 2}
            map_zona = {
                "Facia/Defensa": 0,
                "Faro/Iluminacion": 1,
                "Puerta/Costado": 2,
                "Radiador/Frente": 3,
                "Suspension/Eje": 4
            }
            
            entrada = pd.DataFrame([[map_cat[categoria], map_zona[zona], severidad]], columns=["cat", "zona", "sev"])
            precio_est = float(modelo_precio.predict(entrada)[0])
            peso_residuos = float(modelo_peso.predict(entrada)[0])
            
            # Cálculo de huella de carbono evitada (manufactura de autopartes + prevención de deshuese prematuro)
            co2_ahorrado = round(peso_residuos * 6.8 + (severidad * 45.0), 1)
            residuos_ahorrados = round(peso_residuos, 1)
            
            precio_min = int(precio_est * 0.90)
            precio_max = int(precio_est * 1.12)
            
            # Recomendación de taller aliado en ZMG
            if zona in ["Facia/Defensa", "Puerta/Costado", "Faro/Iluminacion"]:
                taller_rec = "Taller Aliado Certificado — Zona Zapopan Centro / Av. Patria (Especialidad Hojalatería y Pintura)"
            elif zona == "Radiador/Frente":
                taller_rec = "Taller Aliado Certificado — Zona Guadalajara Minerva / Vallarta (Especialidad Enfriamiento y Frente)"
            else:
                taller_rec = "Taller Aliado Certificado — Zona Periférico Sur / López Mateos (Especialidad Suspensión y Chasis)"
            
            # Generar Folio Único (KBX-001, KBX-002...)
            siguiente_num = len(folios_actuales) + 1
            folio_id = f"KBX-{siguiente_num:03d}"
            fecha_hoy = datetime.now().strftime("%Y-%m-%d %H:%M")
            
            # Nivel 1: Registrar en Google Sheets como "Cotizado"
            payload = {
                "action": "create",
                "Folio": folio_id,
                "Fecha": fecha_hoy,
                "Vehiculo": f"{vehiculo.strip()} ({anio}) - {categoria}",
                "Dano": f"{zona} [Sev {severidad}]: {detalles.strip()}",
                "Presupuesto_MXN": f"${precio_min:,} - ${precio_max:,} MXN",
                "CO2_kg": co2_ahorrado,
                "Residuos_kg": residuos_ahorrados,
                "Estado": "Cotizado",
                "Contacto": contacto.strip()
            }
            
            guardado_ok = False
            if SHEETS_URL:
                try:
                    resp = requests.post(SHEETS_URL, json=payload, timeout=12)
                    if resp.status_code == 200:
                        guardado_ok = True
                except Exception:
                    pass
            
            st.success(f"¡Diagnóstico completado! Tu Folio Único es: **{folio_id}**")
            
            with st.container(border=True):
                st.markdown(f"### 📋 Resumen del Folio {folio_id}")
                st.write(f"**Vehículo:** {vehiculo} ({anio}) • Categoría: {categoria}")
                st.write(f"**Daño evaluado:** {zona} (Severidad {severidad}/3)")
                st.write(f"**Presupuesto Estimado en Jalisco:** **${precio_min:,} - ${precio_max:,} MXN**")
                st.write(f"**Taller Asignado:** {taller_rec}")
                
                st.divider()
                st.markdown("#### 🌱 Simulación de Impacto Ambiental (Nivel 1)")
                m1, m2 = st.columns(2)
                m1.metric("CO₂ que evitarás emitir", f"{co2_ahorrado} kg")
                m2.metric("Chatarra y residuos evitados", f"{residuos_ahorrados} kg")
Usa el código con precaución.
st.info("Este ahorro ecológico ya quedó registrado en tu cotización. Se sumará al Marcador Global en cuanto el taller confirme tu reparación.")
if guardado_ok:
st.caption("✅ Folio sincronizado en la nube de Karbnix y notificado al equipo.")
else:
st.caption("⚠️ Nota: Verifica la conexión de SHEETS_URL si el folio no aparece en tu hoja.")
with tab_admin:
st.subheader("Verificación de Reparaciones (Nivel 2)")
st.write("Cambia el estado de un folio a Reparado únicamente cuando el taller confirme la entrega del vehículo.")
pwd = st.text_input("Contraseña de Administrador", type="password")
if pwd:
if pwd == ADMIN_PASSWORD:
st.success("Acceso autorizado, José.")
if not folios_actuales:
st.info("Aún no hay folios registrados o no se pudo leer Google Sheets.")
else:
df_folios = pd.DataFrame(folios_actuales)
st.dataframe(df_folios, use_container_width=True)
pendientes = [f.get("Folio") for f in folios_actuales if str(f.get("Estado", "")).strip().lower() != "reparado"]
if pendientes:
folio_sel = st.selectbox("Selecciona el Folio a verificar como Reparado:", pendientes)
if st.button("✅ Confirmar Reparación y Sumar al Marcador Global"):
try:
upd = requests.post(
SHEETS_URL,
json={"action": "update", "Folio": folio_sel, "Estado": "Reparado"},
timeout=12
)
if upd.status_code == 200:
st.success(f"¡Folio {folio_sel} actualizado a Reparado! Recargando marcador...")
time.sleep(1.5)
st.rerun()
else:
st.error("Error al actualizar en Google Sheets.")
except Exception as e:
st.error(f"Error de conexión: {e}")
else:
st.info("Todos los folios registrados ya están marcados como Reparados.")
else:
st.error("Contraseña incorrecta.")

---

### 2. Pasos para subirlo a GitHub y probarlo hoy mismo

1. **Pega el código en GitHub:**
   * Entra a tu repositorio de KarbnixMini en **GitHub** (`github.com`) y abre el archivo **`app.py`**.
   * Haz clic en el ícono del **lápiz (Edit this file)** arriba a la derecha.
   * Selecciona todo el texto anterior (`Ctrl + A` / `Cmd + A`), bórralo y pega el código nuevo de arriba.
   * Haz clic en el botón verde **Commit changes...** dos veces para guardar.

2. **Verifica en Streamlit Community Cloud:**
   * Entra a tu aplicación en **Streamlit** (`share.streamlit.io` o la URL directa de tu app). Streamlit detectará el cambio en GitHub automáticamente y recargará la página en unos 15–30 segundos.
   * **Ojo con un detalle de tus Secrets:** En tu expediente figura que `SHEETS_URL` tiene `https://google.com`. Asegúrate en Streamlit (**Settings -> Secrets**) de que `SHEETS_URL` tenga tu enlace real de Google Apps Script que termina en `/exec` (el de `script.google.com/macros/s/.../exec`), si no, no podrá guardar en tu Google Sheets.

3. **Haz tu primera prueba en vivo (Nivel 1 y Nivel 2):**
   * **Prueba Nivel 1:** Llena el formulario con un auto de ejemplo (ej. *Nissan Versa 2018*, *Facia/Defensa*, *Severidad 2*) y haz clic en **Generar Diagnóstico**. Verifica que te dé el folio **KBX-001** y que aparezca una nueva fila en tu hoja `Folios` de Google Sheets en estado `"Cotizado"`.
   * **Prueba Nivel 2:** Ve a la pestaña **Panel Admin (José)**, ingresa tu contraseña (`ADMIN_PASSWORD`), selecciona `KBX-001` y haz clic en **Confirmar Reparación**. Verás cómo el contador superior sube de `0` a `1` vehículo rescatado.

4. **Enlaza en Carrd:**
   * Copia la URL pública de tu app de Streamlit (ej. `https://tu-app-karbnix.streamlit.app`).
   * Entra a tu editor de **Carrd**, selecciona tu botón principal (ej. *"Cotizar con KarbnixMini"* o *"Diagnosticar mi Auto"*), pega esa URL en el campo **URL** y guarda los cambios.

<FollowUp>
Cuando subas el código a GitHub, dime:
* Si **Streamlit cargó sin errores**
* Si el folio **KBX-001 se guardó en Google Sheets**

Así revisamos que tu Google Apps Script responda bien al `create` y `update`.
</FollowUp>
