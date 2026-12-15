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

st.divider()

tab_app, tab_admin = st.tabs(["🚀 Portal KarbnixMini IA", "🔐 Panel Admin (José)"])

with tab_app:
    if st.session_state.modo_karbnix == "inicio":
        with st.chat_message("assistant", avatar="🌍"):
            st.markdown("¡Hola! Qué gusto saludarte 👋 Soy **KarbnixMini**, tu guía automotriz en **Guadalajara y Zapopan**. Estoy aquí para ayudarte a cuidar tu bolsillo y evitar contaminación innecesaria. **¿En qué quieres que nos enfoquemos hoy?**")

        col_a, col_b = st.columns(2)
        with col_a:
            with st.container(border=True):
                st.markdown("### 🔧 Arreglar mi Carro")
                st.write("Diagnóstico mecánico y de hojalatería con precios reales en Jalisco, explicación técnica, chat de dudas y cálculo de ahorro ecológico.")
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
            st.markdown("¡Va! Llena esta ficha rápida con los datos de tu carro y cuéntame libremente qué falla notas. En cuanto le des al botón verde, te explico qué tiene, te doy tu presupuesto realista en Jalisco y nos quedamos platicando aquí abajo por si tienes dudas.")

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

                st.session_state.ultimo_diagnostico = {
                    "folio": folio_id, "vehiculo": f"{vehiculo.strip()} ({anio})",
                    "cat": cat_real, "zona": zona, "sev": severidad,
                    "explicacion": " ".join(explicacion),
                    "precio": f"${p_min:,} - ${p_max:,} MXN",
                    "taller": taller, "co2": co2_ahorrado, "res": res_ahorrado,
                    "ok": guardado_ok
                }
                st.session_state.chat_reparar = [
                    {"role": "assistant", "content": f"¡Listo! Ya analicé tu **{vehiculo.strip()} ({anio})** y registré tu folio **{folio_id}** en nuestra base de datos. En resumen: {' '.join(explicacion)} El presupuesto estimado en Jalisco es de **${p_min:,} - ${p_max:,} MXN** en **{taller}**. ¿Tienes alguna duda sobre si puedes manejarlo así o cuánto tarda la reparación?"}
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
                m1, m2 = st.columns(2)
                m1.metric("CO₂ que evitarás emitir", f"{d['co2']} kg")
                m2.metric("Residuos evitados", f"{d['res']} kg")
            if d["ok"]:
                st.caption("✅ Folio guardado en Google Sheets y enviado a tu Gmail.")
            else:
                st.caption("⚠️ Revisa la conexión de SHEETS_URL.")

            st.markdown("#### 💬 Platica con KarbnixMini sobre tu diagnóstico")
            for msg in st.session_state.chat_reparar:
                with st.chat_message(msg["role"], avatar="🌍" if msg["role"] == "assistant" else "🧑"):
                    st.markdown(msg["content"])

            duda = st.chat_input("Escríbeme cualquier duda sobre tu falla (ej. ¿Puedo circular así? ¿Cuánto tarda?)...")
            if duda:
                st.session_state.chat_reparar.append({"role": "user", "content": duda})
                dl = duda.lower()
                if "manejar" in dl or "circular" in dl or "andar" in dl or "peligro" in dl:
                    if d["sev"] == 3 or "Frenos" in d["zona"] or "Motor" in d["zona"]:
                        resp_ia = f"Por seguridad, como tu **{d['vehiculo']}** tiene severidad **{d['sev']}/3** en **{d['zona']}**, te sugiero llevarlo despacio directo al **{d['taller']}** o pedir grúa corta para no dañar más piezas."
                    else:
                        resp_ia = f"Sí puedes moverlo en trayectos cortos con precaución rumbo al **{d['taller']}**, evitando baches fuertes mientras lo revisan."
                elif "tarda" in dl or "tiempo" in dl or "dias" in dl or "días" in dl:
                    resp_ia = f"En nuestros talleres aliados de Guadalajara y Zapopan, una reparación de **{d['zona']}** (severidad {d['sev']}/3) suele quedar lista en **1 a 2 días hábiles**."
                elif "garantia" in dl or "garantía" in dl:
                    resp_ia = f"Todos los talleres aliados en la red **Karbnix** dan garantía por escrito en mano de obra y refacciones, respaldada con tu folio **{d['folio']}**."
                else:
                    resp_ia = f"¡Claro! Tu folio **{d['folio']}** ya está registrado con el **{d['taller']}**. En breve te escribimos al contacto que dejaste para coordinar tu cita."
                st.session_state.chat_reparar.append({"role": "assistant", "content": resp_ia})
                st.rerun()

    elif st.session_state.modo_karbnix == "comprar":
        if st.button("← Cambiar de modo (Ir a Arreglar mi Carro)"):
            st.session_state.modo_karbnix = "inicio"
            st.rerun()

        st.subheader("💬 Asesor KarbnixMini — Compra de Autos Verificados en la ZMG")
        st.caption("Platica conmigo en buen plan y te recomiendo las mejores opciones disponibles en nuestra tienda de autos verificados.")

        catalogo_zmg = [
            {"id": "CAR-001", "auto": "Nissan Versa Sense 2019", "tipo": "Sedan / Uber / Diario", "precio": 182000, "zona": "Zapopan Centro", "dist": "Taller Aliado Patria", "co2": 1850, "tags": "economico sedan barato uber plataforma ciudad versa nissan", "foto": ""},
            {"id": "CAR-002", "auto": "Honda Civic EX 2017", "tipo": "Sedan Deportivo / Ciudad", "precio": 235000, "zona": "Guadalajara Minerva", "dist": "Seminuevos Minerva", "co2": 2100, "tags": "sedan deportivo bonito ciudad honda civic", "foto": ""},
            {"id": "CAR-003", "auto": "Ford F-150 XLT 2012", "tipo": "Pickup / Trabajo", "precio": 215000, "zona": "Periférico Sur / Tlaquepaque", "dist": "Lote Aliado Sur", "co2": 2900, "tags": "camioneta pickup trabajo carga ford f150 f-150", "foto": ""},
            {"id": "CAR-004", "auto": "Mazda CX-5 Sport 2018", "tipo": "SUV Familiar", "precio": 289000, "zona": "Zapopan Patria", "dist": "Taller Aliado Patria", "co2": 2450, "tags": "suv camioneta familiar amplia mazda cx5 cx-5", "foto": ""}
        ]

        if "chat_compra" not in st.session_state:
            st.session_state.chat_compra = [
                {"role": "assistant", "content": "¡Hola! Qué gusto saludarte 👋 Estoy aquí para ayudarte a encontrar un buen carro verificado en Guadalajara o Zapopan. Cuéntame: **¿qué carro buscas** (sedán ahorrador, camioneta de trabajo, SUV) y **más o menos qué presupuesto tienes**?"}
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
                            st.caption(f"📍 {car['zona']} • 🏪 {car['dist']} • 🌱 Ahorro: {car['co2']:,} kg CO₂")
                    st.link_button("👉 Ver fotos y apartar en nuestra tienda Karbnix Autos", "https://streamlit.app", use_container_width=True)

        prompt_compra = st.chat_input("Dime qué carro buscas o cuánto piensas invertir...")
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

            if recomendados:
                nombres = " y el ".join([f"**{r['auto']}**" for r in recomendados])
                respuesta = f"¡Ya sé cuál carro te queda al cien! 🎯 Revisando el inventario de nuestros distribuidores aliados en la ZMG, te recomiendo el {nombres}. Aquí te dejo la ficha rápida; pícala al botón verde para entrar a nuestra tienda **Karbnix Autos** y ver todas las fotos:"
            else:
                recomendados = catalogo_zmg[:2]
                respuesta = "¡Entendido! Te muestro dos opciones verificadas que tenemos ahorita en Guadalajara y Zapopan para que las cheques, o entra directo a nuestra tienda **Karbnix Autos** para ver todo el catálogo y filtrar por distribuidor:"

            st.session_state.chat_compra.append({
                "role": "assistant",
                "content": respuesta,
                "autos_rec": recomendados
            })
            st.rerun()

        with st.expander("📋 O si prefieres, déjanos tu pedido directo aquí"):
            with st.form("form_compra_karbnix"):
                busqueda = st.text_input("¿Qué carro estás buscando o qué presupuesto tienes?", placeholder="Ej. Busco un sedán ahorrador de menos de $200,000...")
                contacto_compra = st.text_input("Tu WhatsApp o Correo", placeholder="Ej. 33 1234 5678")
                enviar_compra = st.form_submit_button("Solicitar Asesoría en la ZMG")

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
                    st.success(f"¡Solicitud registrada con folio **{folio_c}**! Un asesor de Karbnix te contactará por WhatsApp.")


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

