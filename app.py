import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
import requests
from datetime import datetime
import time
import re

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
GROQ_API_KEY = st.secrets.get("GROQ_API_KEY", "")

def responder_ia_karbnix(historial_mensajes, contexto_sistema):
    if GROQ_API_KEY:
        try:
            mensajes_api = [{"role": "system", "content": contexto_sistema}]
            for m in historial_mensajes[-8:]:
                mensajes_api.append({"role": m["role"], "content": m["content"]})
            res = requests.post(
                "https://groq.com",
                headers={"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"},
                json={"model": "llama-3.3-70b-versatile", "messages": mensajes_api, "temperature": 0.7, "max_tokens": 380},
                timeout=12
            )
            if res.status_code == 200:
                return res.json()["choices"][0]["message"]["content"]
        except Exception:
            pass
    return None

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

@st.cache_data(ttl=60)
def obtener_inventario():
    url_csv = "https://google.com"
    try:
        df = pd.read_csv(url_csv)
        if "Estado" not in df.columns:
            return []
        disponibles = df[df["Estado"].astype(str).str.strip().str.lower() == "disponible"]
        catalogo = []
        for _, row in disponibles.iterrows():
            auto_nombre = str(row.get("Auto", "")).strip()
            anio_val = str(row.get("Anio", "")).replace(".0", "").strip()
            zona_nombre = str(row.get("Zona_ZMG", "")).strip()
            dist_nombre = str(row.get("Distribuidor", "")).strip()
            foto_val = str(row.get("Foto_URL", "")).strip() if pd.notna(row.get("Foto_URL")) else ""
            if not foto_val.startswith("http"):
                foto_val = ""
            try:
                precio_val = int(float(str(row.get("Precio_MXN", 0)).replace(",", "").replace("$", "")))
            except Exception:
                precio_val = 0

            tags_auto = f"{auto_nombre} {anio_val} {zona_nombre} {dist_nombre} sedan suv camioneta trabajo economico".lower()
            catalogo.append({
                "id": str(row.get("ID_Auto", "")).strip(),
                "auto": f"{auto_nombre} {anio_val}".strip(),
                "precio": precio_val,
                "zona": zona_nombre,
                "dist": dist_nombre,
                "co2": 2100,
                "tags": tags_auto,
                "foto": foto_val
            })
        return catalogo
    except Exception:
        return []

folios_actuales = obtener_folios()
reparados = [f for f in folios_actuales if str(f.get("Estado", "")).strip().lower() == "reparado"]
total_autos = len(reparados)
total_co2 = sum(float(f.get("CO2_kg", 0) or 0) for f in reparados)
total_residuos = sum(float(f.get("Residuos_kg", 0) or 0) for f in reparados)

if "modo_karbnix" not in st.session_state:
    st.session_state.modo_karbnix = "inicio"
if "chat_reparar" not in st.session_state:
    st.session_state.chat_reparar = []
if "ultimo_diagnostico" not in st.session_state:
    st.session_state.ultimo_diagnostico = None

st.title("🌍 KarbnixMini IA")
st.caption("Inteligencia Artificial de Economía Circular Automotriz • Guadalajara & Zapopan, Jalisco")

with st.container(border=True):
    st.markdown("##### 🌱 Impacto Ambiental Real Verificado (Comunidad Karbnix)")
    c1, c2, c3 = st.columns(3)
    c1.metric("Vehículos Rescatados", f"{total_autos}")
    c2.metric("CO₂ Evitado (kg)", f"{total_co2:,.1f}")
    c3.metric("Residuos Evitados (kg)", f"{total_residuos:,.1f}")
    st.caption("Marcador anti-inflación: solo suma vehículos confirmados como reparados en talleres certificados.")
    with st.expander("🔬 ¿Cómo calculamos el CO₂ y por qué reparamos en lugar de desechar?"):
        st.markdown("""
        En la industria automotriz, fabricar una autoparte nueva desde cero genera una huella oculta muy alta:
        * **Acero y aluminio automotriz:** Producir 1 kg de acero virgen emite ~**1.85 kg de CO₂** (y hasta **8.2 kg de CO₂** en aluminio de rines o carrocería).
        * **Polímeros y fascias (plástico ABS/PP):** Cada kilogramo de plástico nuevo más horneado de pintura automotriz emite ~**3.5 kg de CO₂**.
        * **Logística y deshuese:** Evitamos la importación de piezas nuevas y el envío prematuro de autos funcionales al yonke (donde un auto completo desechado representa más de **2,100 kg de CO₂** en manufactura de reemplazo).
        """)

st.divider()

tab_app, tab_admin = st.tabs(["🚀 Portal KarbnixMini IA", "🔐 Panel Admin (José)"])

with tab_app:
    if st.session_state.modo_karbnix == "inicio":
        with st.chat_message("assistant", avatar="🌍"):
            st.markdown("¡Qué onda! Qué gusto saludarte 👋 Soy **KarbnixMini**, tu copiloto automotriz en **Guadalajara y Zapopan**. Mi chamba es ayudarte a ahorrar dinero evitando reparaciones abusivas o compras con fraude, mientras cuidamos el aire de nuestra ciudad. **¿Qué hacemos hoy con tu carro?**")

        col_a, col_b = st.columns(2)
        with col_a:
            with st.container(border=True):
                st.markdown("### 🔧 Arreglar mi Carro")
                st.write("Diagnóstico mecánico y de hojalatería con precios reales en Jalisco, explicación técnica, chat amigable de dudas y cálculo científico de CO₂.")
                if st.button("Diagnosticar y Cotizar", use_container_width=True):
                    st.session_state.modo_karbnix = "reparar"
                    st.rerun()
        with col_b:
            with st.container(border=True):
                st.markdown("### 🚗 Comprar un Carro")
                st.write("Platica conmigo en buen plan para recomendarte autos verificados por nuestros talleres y socios aliados en la ZMG, con enlace directo a nuestra tienda.")
                if st.button("Buscar Auto en la ZMG", use_container_width=True):
                    st.session_state.modo_karbnix = "comprar"
                    st.rerun()

    elif st.session_state.modo_karbnix == "reparar":
        nav1, nav2 = st.columns(2)
        if nav1.button("← Cambiar de modo (Volver al inicio)"):
            st.session_state.modo_karbnix = "inicio"
            st.rerun()
        nav2.link_button("🚗 Ir a Tienda Karbnix Autos", "https://streamlit.app", use_container_width=True)

        with st.chat_message("assistant", avatar="🌍"):
            st.markdown("¡Va! Llena esta ficha rápida con los datos de tu carro y cuéntame libremente qué falla notas. En cuanto le des al botón verde, te explico qué tiene, cuánto CO₂ real evitas y nos quedamos platicando aquí abajo como cuates por si tienes dudas o si prefieres cambiar de auto.")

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
                if "freno" in d_lower or "balata" in d_lower or "chilla" in d_lower:
                    explicacion.append("Desgaste en balatas o rectificado de discos; revisión preventiva clave para frenado seguro.")
                if not explicacion:
                    explicacion.append(f"Inspección técnica en {zona.lower()} con reemplazo selectivo de componentes dañados para evitar desecho prematuro.")

                co2_manufactura = round(peso_res * 4.6, 1)
                co2_logistica = round(severidad * 38.0, 1)
                co2_ahorrado = round(co2_manufactura + co2_logistica, 1)
                arboles_equiv = round(co2_ahorrado / 21.7, 1)
                km_equiv = int(co2_ahorrado / 0.19)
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

                st.session_state.ultimo_diagnostico = {
                    "folio": folio_id, "vehiculo": f"{vehiculo.strip()} ({anio})",
                    "cat": cat_real, "zona": zona, "sev": severidad,
                    "explicacion": " ".join(explicacion),
                    "precio": f"${p_min:,} - ${p_max:,} MXN",
                    "taller": taller, "co2": co2_ahorrado, "res": res_ahorrado,
                    "co2_manuf": co2_manufactura, "co2_log": co2_logistica,
                    "arboles": arboles_equiv, "km": km_equiv, "ok": guardado_ok
                }
                st.session_state.chat_reparar = [
                    {"role": "assistant", "content": f"¡Listo! Ya revisé tu **{vehiculo.strip()} ({anio})** y aparté tu folio **{folio_id}**. En pocas palabras: {' '.join(explicacion)} El presupuesto estimado en Jalisco es de **${p_min:,} - ${p_max:,} MXN** en **{taller}**.\n\nAdemás, al reparar en vez de desechar **{res_ahorrado} kg de piezas**, evitas **{co2_ahorrado} kg de CO₂** (lo mismo que absorben **{arboles_equiv} árboles en un año** o dejar de manejar **{km_equiv:,} km**). ¿Cómo ves el presupuesto? Si tienes dudas o estás pensando si mejor te conviene cambiar de carro, platícalo conmigo aquí abajo."}
                ]

        if st.session_state.ultimo_diagnostico:
            d = st.session_state.ultimo_diagnostico
            st.success(f"¡Diagnóstico completado! Tu Folio Único es: **{d['folio']}**")
            with st.container(border=True):

                st.markdown(f"### 📋 Resumen Técnico — Folio {d['folio']}")
                st.write(f"**Vehículo:** {d['vehiculo']} • Segmento: {d['cat']}")
                st.write(f"**¿Qué tiene tu vehículo?** {d['explicacion']}")
                st.write(f"**Presupuesto Realista en Jalisco:** **{d['precio']}**")
                st.write(f"**Taller Asignado:** {d['taller']}")
                st.divider()
                m1, m2, m3 = st.columns(3)
                m1.metric("CO₂ Evitado Total", f"{d['co2']} kg")
                m2.metric("Chatarra Evitada", f"{d['res']} kg")
                m3.metric("Equivalente", f"🌳 {d['arboles']} árboles/año")
                st.caption(f"Desglose científico: {d['co2_manuf']} kg de CO₂ evitados por no fundir/moldear {d['res']} kg de acero/plástico virgen + {d['co2_log']} kg por logística y pintura, equivalente a {d['km']:,} km de conducción urbana.")
            if d["ok"]:
                st.caption("✅ Folio guardado en Google Sheets y enviado a tu Gmail.")
            else:
                st.caption("⚠️ Revisa la conexión de SHEETS_URL.")

            st.markdown("#### 💬 Platica con KarbnixMini (Asesoría humana en tiempo real)")
            for msg in st.session_state.chat_reparar:
                with st.chat_message(msg["role"], avatar="🌍" if msg["role"] == "assistant" else "🧑"):
                    st.markdown(msg["content"])

            duda = st.chat_input("Platica conmigo: pregúntame lo que quieras sobre tu carro, tiempos o si te conviene cambiarlo...")
            if duda:
                st.session_state.chat_reparar.append({"role": "user", "content": duda})
                prompt_sys = (
                    f"Eres KarbnixMini, un asesor automotriz mexicano amigable, empático, platicador y experto en economía circular en Guadalajara y Zapopan, Jalisco. "
                    f"Hablas en buen plan, natural y cercano (sin sonar robótico), pero siempre enfocado en ayudar al usuario. "
                    f"Contexto del cliente: tiene un {d['vehiculo']} (folio {d['folio']}), falla en {d['zona']} (severidad {d['sev']}/3), explicación: {d['explicacion']}, "
                    f"presupuesto estimado {d['precio']} en {d['taller']}, ahorrando {d['co2']} kg de CO2 ({d['arboles']} árboles/año). "
                    f"Si el usuario saluda o pregunta cómo estás, respóndele cálidamente como un amigo y pregúntale cómo le puedes ayudar con su carro. "
                    f"Si menciona que quiere cambiar de vehículo, comprar otro o vender el suyo, dile con entusiasmo que en nuestra tienda hermana Karbnix Autos (https://streamlit.app) "
                    f"tenemos autos seminuevos verificados mecánicamente en Guadalajara y Zapopan por nuestros talleres aliados, e invítalo a entrar."
                )
                resp_ia = responder_ia_karbnix(st.session_state.chat_reparar, prompt_sys)
                if not resp_ia:
                    dl = duda.lower()
                    if any(w in dl for w in ["hola", "como estas", "cómo estás", "que onda", "qué onda", "buenos", "buenas"]):
                        resp_ia = f"¡Hola! Todo excelente por acá en Guadalajara, listo para echarle la mano a tu **{d['vehiculo']}** 😄 ¿Cómo te sientes con el diagnóstico que te di? Si tienes cualquier duda de mecánica o de si te conviene más arreglarlo o cambiarlo, aquí ando."
                    elif any(w in dl for w in ["cambiar", "vender", "otro carro", "otro auto", "comprar", "donde"]):
                        resp_ia = f"¡Claro que sí! Si ya estás pensando en renovar tu **{d['vehiculo']}**, date una vuelta por nuestra tienda oficial **Karbnix Autos** (`https://streamlit.app`). Ahí conectamos directo con lotes y talleres verificados en Guadalajara y Zapopan para que cambies de carro sin riesgos de fraude."
                    elif any(w in dl for w in ["manejar", "circular", "andar", "peligro"]):
                        resp_ia = f"Por precaución, como es severidad **{d['sev']}/3** en **{d['zona']}**, te recomiendo llevarlo con cuidado directo al **{d['taller']}** para evitar que desgaste otras piezas."
                    elif any(w in dl for w in ["tarda", "tiempo", "dias", "días"]):
                        resp_ia = f"En nuestros talleres aliados de la ZMG esa reparación suele quedar lista en **1 a 2 días hábiles**, respaldada con tu folio **{d['folio']}**."
                    else:
                        resp_ia = f"¡Te entiendo perfecto! Con tu folio **{d['folio']}** ya tienes asegurado el diagnóstico en **{d['taller']}**. Si quieres que revisemos otra falla o prefieres ver opciones para cambiar de auto en **Karbnix Autos** (`https://streamlit.app`), dime con confianza."
                st.session_state.chat_reparar.append({"role": "assistant", "content": resp_ia})
                st.rerun()


    elif st.session_state.modo_karbnix == "comprar":
        if st.button("← Cambiar de modo (Ir a Arreglar mi Carro)"):
            st.session_state.modo_karbnix = "inicio"
            st.rerun()

        st.subheader("💬 Asesor KarbnixMini — Compra de Autos Verificados en la ZMG")
        st.caption("Platica conmigo en buen plan y te recomiendo las mejores opciones disponibles en nuestra tienda de autos verificados.")

        catalogo_zmg = obtener_inventario()

        if "chat_compra" not in st.session_state:
            st.session_state.chat_compra = [
                {"role": "assistant", "content": "¡Hola! Qué gusto saludarte 👋 Estoy aquí para ayudarte a encontrar un buen carro verificado en Guadalajara o Zapopan. Cuéntame con confianza: **¿cómo estás, qué tipo de carro buscas** (sedán ahorrador, camioneta de trabajo, SUV) y **más o menos cuánto piensas invertir**?"}
            ]

        for msg in st.session_state.chat_compra:
            with st.chat_message(msg["role"], avatar="🌍" if msg["role"] == "assistant" else "🧑"):
                st.markdown(msg["content"])
                if "autos_rec" in msg and msg["autos_rec"]:
                    for car in msg["autos_rec"]:
                        with st.container(border=True):
                            if car["foto"]:
                                st.image(car["foto"], use_container_width=True)
                            st.markdown(f"**🚗 {car['auto']}** — **${car['precio']:,} MXN**")
                            st.caption(f"📍 {car['zona']} • 🏪 {car['dist']} • 🌱 Ahorro circular: {car['co2']:,} kg CO₂ (evita fundir auto nuevo)")
                    st.link_button("👉 Ver fotos y apartar en nuestra tienda Karbnix Autos", "https://streamlit.app", use_container_width=True)

        prompt_compra = st.chat_input("Platica conmigo: dime qué carro buscas, salúdame o cuéntame tu presupuesto...")
        if prompt_compra:
            st.session_state.chat_compra.append({"role": "user", "content": prompt_compra})
            txt = prompt_compra.lower()

            nums = [int(n.replace(",", "")) for n in re.findall(r"\d[\d,]*", txt)]
            presupuesto_max = None
            for n in nums:
                if n >= 50000:
                    presupuesto_max = n
                elif 50 <= n <= 900 and "mil" in txt:
                    presupuesto_max = n * 1000

            coincidencias = []
            for c in catalogo_zmg:
                score = 0
                for palabra in txt.split():
                    if len(palabra) > 2 and palabra in c["tags"]:
                        score += 2
                if presupuesto_max and c["precio"] <= (presupuesto_max * 1.15):
                    score += 3
                if score > 0:
                    coincidencias.append((score, c))

            coincidencias.sort(key=lambda x: x[0], reverse=True)
            recomendados = [item[1] for item in coincidencias[:2]]
            if not recomendados and catalogo_zmg:
                recomendados = catalogo_zmg[:2]

            prompt_sys_compra = (
                "Eres KarbnixMini, un asesor automotriz mexicano súper amigable, platicador y confiable en Guadalajara y Zapopan, Jalisco. "
                "Ayudas a las personas a elegir un buen auto seminuevo verificado mecánicamente por talleres aliados (economía circular: comprar seminuevo verificado evita ~2,100 kg de CO2 de fabricar un auto nuevo). "
                f"Catálogo actual disponible en Google Sheets: {catalogo_zmg}. "
                "Responde de forma natural, cálida y humana a lo que diga el usuario, recomiéndale las mejores opciones del catálogo si aplica e invítalo a entrar a nuestra tienda Karbnix Autos (https://streamlit.app) para ver las fotos y agendar cita."
            )
            resp_ia_compra = responder_ia_karbnix(st.session_state.chat_compra, prompt_sys_compra)
            if not resp_ia_compra:
                if recomendados:
                    nombres = ", ".join([f"**{r['auto']}** (${r['precio']:,} MXN)" for r in recomendados])
                    resp_ia_compra = f"¡Qué buena onda! Mira, revisando nuestro inventario verificado en la ZMG, estas opciones te pueden latir mucho: {nombres}. Todos están revisados por talleres aliados para que compres seguro y evites ~2,100 kg de CO₂. ¿Cuál te llama más la atención?"
                else:
                    resp_ia_compra = "¡Qué gusto saludarte! Por el momento estamos actualizando nuestro inventario de autos verificados en Guadalajara y Zapopan, pero date una vuelta por **Karbnix Autos** (`https://streamlit.app`) o dime qué modelo buscas para conseguírtelo."

            st.session_state.chat_compra.append({
                "role": "assistant",
                "content": resp_ia_compra,
                "autos_rec": recomendados
            })
            st.rerun()

with tab_admin:
    st.subheader("🔐 Panel de Administración (José)")
    pwd = st.text_input("Contraseña de Administrador", type="password")
    if pwd and pwd == ADMIN_PASSWORD:
        st.success("Acceso concedido.")
        if st.button("🔄 Actualizar datos desde Google Sheets"):
            st.cache_data.clear()
            st.rerun()

        st.markdown("#### 📋 Folios Registrados")
        if folios_actuales:
            st.dataframe(pd.DataFrame(folios_actuales), use_container_width=True)
        else:
            st.info("No hay folios cargados o revisa la conexión de SHEETS_URL.")

        st.markdown("#### 🚗 Inventario Activo (Pestaña Inventario)")
        inv_actual = obtener_inventario()
        if inv_actual:
            st.dataframe(pd.DataFrame(inv_actual), use_container_width=True)
        else:
            st.warning("No se detectaron autos disponibles. Verifica que tu hoja esté publicada en la web (Archivo > Compartir > Publicar en la web).")
    elif pwd:
        st.error("Contraseña incorrecta.")

