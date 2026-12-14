import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
import requests
from datetime import datetime
import time

st.set_page_config(page_title="KarbnixMini | AutoTech Circular Jalisco", page_icon="🌍", layout="centered")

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
    # cat: 0=Economico, 1=Sedan_Medio, 2=SUV_Pickup, 3=Deportivo_Lujo
    # zona: 0=Facia/Hojalateria, 1=Faro/Electrico, 2=Puerta/Costado, 3=Motor/Fugas, 4=Suspension/Amortiguadores, 5=Transmision/Frenos
    datos = [[0,0,1,2200,7],[0,0,2,3900,11],[0,0,3,5800,15],[0,1,1,1600,2],[0,1,2,2800,4],[0,1,3,4400,6],[0,2,1,2900,12],[0,2,2,4900,22],[0,2,3,7800,32],[0,3,1,1800,5],[0,3,2,4200,12],[0,3,3,9500,25],[0,4,1,2100,8],[0,4,2,3800,16],[0,4,3,6900,28],[0,5,1,1900,6],[0,5,2,4500,14],[0,5,3,8900,30],[1,0,1,3200,10],[1,0,2,5500,15],[1,0,3,8200,21],[1,1,1,2400,3],[1,1,2,4200,5],[1,1,3,6800,8],[1,2,1,4100,16],[1,2,2,7200,28],[1,2,3,11500,42],[1,3,1,2500,6],[1,3,2,5800,15],[1,3,3,13200,32],[1,4,1,2800,10],[1,4,2,5200,20],[1,4,3,9400,35],[1,5,1,2600,8],[1,5,2,6200,18],[1,5,3,12400,38],[2,0,1,4200,14],[2,0,2,7400,21],[2,0,3,11200,29],[2,1,1,3200,4],[2,1,2,5600,7],[2,1,3,8900,10],[2,2,1,5600,22],[2,2,2,9800,38],[2,2,3,15400,55],[2,3,1,3200,8],[2,3,2,7200,18],[2,3,3,16800,40],[2,4,1,3500,14],[2,4,2,6800,26],[2,4,3,12800,45],[2,5,1,3400,10],[2,5,2,7900,22],[2,5,3,15900,48],[3,0,1,28000,12],[3,0,2,65000,20],[3,0,3,145000,30],[3,1,1,18000,4],[3,1,2,42000,7],[3,1,3,88000,11],[3,2,1,35000,18],[3,2,2,82000,32],[3,2,3,175000,48],[3,3,1,22000,8],[3,3,2,58000,18],[3,3,3,160000,38],[3,4,1,25000,14],[3,4,2,68000,25],[3,4,3,155000,42],[3,5,1,24000,10],[3,5,2,64000,22],[3,5,3,165000,45]]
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

if "modo_karbnix" not in st.session_state:
    st.session_state.modo_karbnix = "inicio"

st.title("🌍 KarbnixMini")
st.caption("Inteligencia Artificial de Economía Circular Automotriz • Guadalajara & Zapopan, Jalisco")

with st.container(border=True):
    st.markdown("##### 🌱 Impacto Ambiental Real Verificado (Comunidad Karbnix)")
    c1, c2, c3 = st.columns(3)
    c1.metric("Vehículos Rescatados", f"{total_autos}")
    c2.metric("CO₂ Evitado (kg)", f"{total_co2:,.1f}")
    c3.metric("Residuos Evitados (kg)", f"{total_residuos:,.1f}")
    st.caption("Marcador anti-inflación: solo suma vehículos confirmados como reparados en talleres certificados.")

st.divider()

tab_app, tab_admin = st.tabs(["🚀 Portal KarbnixMini IA", "🔐 Panel Admin (José)"])

with tab_app:
    if st.session_state.modo_karbnix == "inicio":
        st.subheader("¿En qué quieres que se enfoque KarbnixMini hoy?")
        st.write("Elige una opción para comenzar:")
        col_a, col_b = st.columns(2)
        with col_a:
            with st.container(border=True):
                st.markdown("### 🔧 Arreglar mi Carro")
                st.write("Diagnóstico mecánico y de hojalatería con precios reales en Jalisco, explicación técnica y cálculo de ahorro ecológico.")
                if st.button("Diagnosticar y Cotizar", use_container_width=True):
                    st.session_state.modo_karbnix = "reparar"
                    st.rerun()
        with col_b:
            with st.container(border=True):
                st.markdown("### 🚗 Comprar un Carro")
                st.write("Asesoría inteligente con inventario verificado de talleres y lotes aliados en la ZMG. Precios justos y cero fraude.")
                if st.button("Buscar Auto en la ZMG", use_container_width=True):
                    st.session_state.modo_karbnix = "comprar"
                    st.rerun()

    elif st.session_state.modo_karbnix == "reparar":
        if st.button("← Cambiar de modo (Ir a Comprar Carro)"):
            st.session_state.modo_karbnix = "inicio"
            st.rerun()

        st.subheader("🔧 Diagnóstico Mecánico y Hojalatería Circular")
        with st.form("form_karbnix"):
            c1, c2 = st.columns(2)
            vehiculo = c1.text_input("Marca y Modelo", placeholder="Ej. Ford F-150, Nissan Versa, BMW Serie 3")
            anio = c2.number_input("Año del Vehículo", min_value=1985, max_value=2027, value=2015, step=1)
            c3, c4 = st.columns(2)
            categoria = c3.selectbox("Segmento del Vehículo", ["Economico", "Sedan_Medio", "SUV_Pickup", "Deportivo_Lujo"])
            zona = c4.selectbox("Zona Principal del Daño", [
                "Motor / Fugas de Aceite",
                "Suspension / Amortiguadores / Rines",
                "Transmision / Frenos / Embrague",
                "Facia / Defensa / Hojalateria",
                "Puerta / Costado / Salpicadera",
                "Faro / Sistema Electrico"
            ])
            severidad = st.select_slider("Nivel de Severidad", options=[1, 2, 3], format_func=lambda x: {1: "1 - Leve (ajuste/fuga menor)", 2: "2 - Moderado (cambio de pieza)", 3: "3 - Fuerte (reparación mayor)"}[x])
            detalles = st.text_area("Describe libremente qué tiene tu carro (obligatorio para diagnóstico preciso)", placeholder="Ej. Chorrea poco aceite por abajo y rechinan los amortiguadores delanteros al pasar topes...")
            foto = st.file_uploader("Foto del daño (Opcional)", type=["jpg", "jpeg", "png"])
            contacto = st.text_input("Tu WhatsApp o Correo", placeholder="Ej. 33 1234 5678")
            enviado = st.form_submit_button("Generar Diagnóstico y Folio Karbnix")

        if enviado:
            if not vehiculo.strip() or not contacto.strip() or not detalles.strip():
                st.warning("Por favor ingresa Marca/Modelo, la descripción de la falla y tu WhatsApp o correo.")
            else:
                v_lower = vehiculo.lower()
                d_lower = detalles.lower()
                marcas_lujo = ["lamborghini", "ferrari", "porsche", "mclaren", "aston", "maserati", "bmw", "mercedes", "audi", "corvette", "jaguar", "land rover"]
                cat_real = "Deportivo_Lujo" if any(m in v_lower for m in marcas_lujo) else categoria

                map_cat = {"Economico": 0, "Sedan_Medio": 1, "SUV_Pickup": 2, "Deportivo_Lujo": 3}
                map_zona = {
                    "Facia / Defensa / Hojalateria": 0,
                    "Faro / Sistema Electrico": 1,
                    "Puerta / Costado / Salpicadera": 2,
                    "Motor / Fugas de Aceite": 3,
                    "Suspension / Amortiguadores / Rines": 4,
                    "Transmision / Frenos / Embrague": 5
                }
                entrada = pd.DataFrame([[map_cat[cat_real], map_zona[zona], severidad]], columns=["cat", "zona", "sev"])
                precio_est = float(modelo_precio.predict(entrada)[0])
                peso_res = float(modelo_peso.predict(entrada)[0])

                # Ajuste realista por año y fallas combinadas escritas en texto libre
                if anio < 2008 and cat_real != "Deportivo_Lujo":
                    precio_est *= 0.78
                explicacion = []
                if "aceite" in d_lower or "fuga" in d_lower or "chorrea" in d_lower:
                    explicacion.append("Posible empaque de cárter, tapa de punterías o retén vencido que requiere sellado y reposición de aceite.")
                if "amortiguador" in d_lower or "suspension" in d_lower or "brinca" in d_lower or "rechina" in d_lower:
                    explicacion.append("Desgaste en amortiguadores, bujes de horquilla o bases; afecta estabilidad y frenado.")
                    if "Motor" in zona:
                        precio_est += (1800 if cat_real != "Deportivo_Lujo" else 22000)
                if "rin" in d_lower or "llanta" in d_lower:
                    explicacion.append("Posible rectificación o reemplazo de rin más alineación y balanceo.")
                    precio_est += (1500 if cat_real != "Deportivo_Lujo" else 35000)
                if not explicacion:
                    explicacion.append(f"Inspección técnica en {zona.lower()} con reemplazo selectivo de componentes dañados para evitar desecho prematuro.")

                co2_ahorrado = round(peso_res * 6.8 + (severidad * 45.0), 1)
                res_ahorrado = round(peso_res, 1)
                p_min, p_max = int(precio_est * 0.88), int(precio_est * 1.12)

                if "Motor" in zona or "Transmision" in zona:
                    taller = "Taller Mecánico Aliado — Zona Guadalajara Centro / Av. Washington (Especialidad Tren Motriz)"
                elif "Suspension" in zona:
                    taller = "Taller Aliado — Zona Periférico Sur / López Mateos (Especialidad Suspensión y Alineación)"
                else:
                    taller = "Taller Aliado Certificado — Zona Zapopan / Av. Patria (Hojalatería, Pintura y Eléctrico)"

                folio_id = f"KBX-{len(folios_actuales) + 1:03d}"
                payload = {
                    "accion": "nuevo",
                    "Folio": folio_id,
                    "Fecha": datetime.now().strftime("%Y-%m-%d %H:%M"),
                    "Vehiculo": f"{vehiculo.strip()} ({anio}) - {cat_real}",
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
                    st.markdown(f"### 📋 Resumen Técnico — Folio {folio_id}")
                    st.write(f"**Vehículo:** {vehiculo} ({anio}) • Segmento: {cat_real}")
                    st.write(f"**¿Qué tiene tu vehículo?** {' '.join(explicacion)}")
                    st.write(f"**Presupuesto Realista en Jalisco:** **${p_min:,} - ${p_max:,} MXN**")
                    st.write(f"**Taller Asignado:** {taller}")
                    st.divider()
                    m1, m2 = st.columns(2)
                    m1.metric("CO₂ que evitarás emitir", f"{co2_ahorrado} kg")
                    m2.metric("Residuos evitados", f"{res_ahorrado} kg")
                if guardado_ok:
                    st.caption("✅ Folio guardado en Google Sheets y enviado a tu Gmail.")
                else:
                    st.caption("⚠️ Revisa la conexión de SHEETS_URL.")


    elif st.session_state.modo_karbnix == "comprar":
        if st.button("← Cambiar de modo (Ir a Arreglar mi Carro)"):
            st.session_state.modo_karbnix = "inicio"
            st.rerun()

        st.subheader("🚗 Asesor Karbnix — Compra de Autos Verificados en la ZMG")
        st.write("Conectamos compradores en Guadalajara y Zapopan con autos revisados mecánicamente por nuestros talleres y socios aliados.")

        catalogo_zmg = [
            {"Auto": "Nissan Versa Sense 2019", "Tipo": "Sedan / Uber / Diario", "Precio_MXN": 182000, "Zona": "Zapopan Centro", "CO2_Ahorrado_kg": 1850},
            {"Auto": "Honda Civic EX 2017", "Tipo": "Sedan Deportivo / Ciudad", "Precio_MXN": 235000, "Zona": "Guadalajara Minerva", "CO2_Ahorrado_kg": 2100},
            {"Auto": "Ford F-150 XLT 2012", "Tipo": "Pickup / Trabajo", "Precio_MXN": 215000, "Zona": "Periférico Sur / Tlaquepaque", "CO2_Ahorrado_kg": 2900},
            {"Auto": "Mazda CX-5 Sport 2018", "Tipo": "SUV Familiar", "Precio_MXN": 289000, "Zona": "Zapopan Patria", "CO2_Ahorrado_kg": 2450}
        ]
        st.dataframe(pd.DataFrame(catalogo_zmg), use_container_width=True, hide_index=True)

        with st.form("form_compra_karbnix"):
            busqueda = st.text_input("¿Qué carro estás buscando o qué presupuesto tienes?", placeholder="Ej. Busco un sedán ahorrador de menos de $200,000 o una camioneta de trabajo...")
            contacto_compra = st.text_input("Tu WhatsApp o Correo para enviarte opciones y agendar prueba de manejo", placeholder="Ej. 33 1234 5678")
            enviar_compra = st.form_submit_button("Solicitar Asesoría y Opciones en la ZMG")

        if enviar_compra:
            if not busqueda.strip() or not contacto_compra.strip():
                st.warning("Escribe qué auto buscas y tu WhatsApp o correo para contactarte.")
            else:
                folio_c = f"KBX-V{len(folios_actuales) + 1:03d}"
                payload_compra = {
                    "accion": "nuevo",
                    "Folio": folio_c,
                    "Fecha": datetime.now().strftime("%Y-%m-%d %H:%M"),
                    "Vehiculo": f"COMPRA: {busqueda.strip()}",
                    "Dano": "Intermediación Venta Auto Aliado ZMG (3%)",
                    "Presupuesto_MXN": "Por cotizar con lote/taller aliado",
                    "CO2_kg": 2100.0,
                    "Residuos_kg": 1150.0,
                    "Estado": "Cotizado",
                    "Contacto": contacto_compra.strip()
                }
                if SHEETS_URL:
                    try:
                        requests.post(SHEETS_URL, json=payload_compra, timeout=12)
                    except Exception:
                        pass
                st.success(f"¡Solicitud registrada con folio **{folio_c}**! Un asesor de Karbnix te contactará por WhatsApp con autos verificados en Guadalajara/Zapopan.")

with tab_admin:
    st.subheader("Verificación de Reparaciones y Ventas (Nivel 2)")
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
                    folio_sel = st.selectbox("Folio a confirmar como Reparado / Cerrado:", pendientes)
                    if st.button("✅ Confirmar y Sumar al Marcador Global"):
                        try:
                            upd = requests.post(SHEETS_URL, json={"accion": "actualizar", "Folio": folio_sel, "Estado": "Reparado"}, timeout=12)
                            if upd.status_code == 200:
                                st.success(f"¡Folio {folio_sel} actualizado!")
                                time.sleep(1.5)
                                st.rerun()
                            else:
                                st.error("Error al actualizar en Google Sheets.")
                        except Exception as e:
                            st.error(f"Error de conexión: {e}")
                else:
                    st.info("Todos los folios ya están confirmados.")
        else:
            st.error("Contraseña incorrecta.")

