def obtener_inventario_real():
    respaldo = [
        {"id": "CAR-001", "auto": "Nissan Versa Sense 2019", "precio": 182000, "zona": "Zapopan Centro", "dist": "Taller Aliado Patria", "co2": 1850, "tags": "economico sedan barato uber plataforma ciudad versa nissan", "foto": ""},
        {"id": "CAR-002", "auto": "Honda Civic EX 2017", "precio": 235000, "zona": "Guadalajara Minerva", "dist": "Seminuevos Minerva", "co2": 2100, "tags": "sedan deportivo bonito ciudad honda civic", "foto": ""}
    ]
    if not SHEETS_URL:
        return respaldo
    try:
        res = requests.get(f"{SHEETS_URL}?tipo=inventario", timeout=10)
        if res.status_code == 200:
            data = res.json()
            if isinstance(data, list) and len(data) > 1 and isinstance(data[0], list):
                headers = [str(h).strip() for h in data[0]]
                filas = [dict(zip(headers, row)) for row in data[1:] if any(row)]
                autos_ok = []
                for f in filas:
                    if str(f.get("Estado", "")).strip().lower() == "disponible":
                        precio_num = int(float(str(f.get("Precio_MXN", "0")).replace("$", "").replace(",", "").strip() or 0))
                        nombre_auto = f"{str(f.get('Auto', '')).strip()} {str(f.get('Anio', '')).strip()}".strip()
                        zona_auto = str(f.get("Zona_ZMG", "ZMG")).strip()
                        dist_auto = str(f.get("Distribuidor", "Socio Karbnix")).strip()
                        autos_ok.append({
                            "id": str(f.get("ID_Auto", "CAR-000")).strip(),
                            "auto": nombre_auto,
                            "precio": precio_num,
                            "zona": zona_auto,
                            "dist": dist_auto,
                            "co2": 2100,
                            "tags": f"{nombre_auto} {zona_auto} {dist_auto} carro auto seminuevo".lower(),
                            "foto": str(f.get("Foto_URL", "")).strip()
                        })
                if autos_ok:
                    return autos_ok
    except Exception:
        pass
    return respaldo

catalogo_zmg = obtener_inventario_real()

    elif st.session_state.modo_karbnix == "comprar":
        if st.button("← Cambiar de modo (Ir a Arreglar mi Carro)"):
            st.session_state.modo_karbnix = "inicio"
            st.rerun()

        st.subheader("💬 Asesor KarbnixMini — Compra de Autos Verificados en la ZMG")
        st.caption("Platica conmigo en buen plan y te recomiendo los carros reales disponibles hoy en nuestra tienda Karbnix Autos.")

        if "chat_compra" not in st.session_state:
            st.session_state.chat_compra = [
                {"role": "assistant", "content": "¡Hola! Qué gusto saludarte 👋 Estoy conectado en vivo con el inventario de nuestros talleres y lotes aliados en Guadalajara y Zapopan. Cuéntame con confianza: **¿cómo estás, qué carro buscas** y **más o menos cuánto piensas invertir**?"}
            ]

        for msg in st.session_state.chat_compra:
            with st.chat_message(msg["role"], avatar="🌍" if msg["role"] == "assistant" else "🧑"):
                st.markdown(msg["content"])
                if "autos_rec" in msg and msg["autos_rec"]:
                    for car in msg["autos_rec"]:
                        with st.container(border=True):
                            if car["foto"].startswith("http"):
                                st.image(car["foto"], use_container_width=True)
                            st.markdown(f"**🚗 {car['auto']}** — **${car['precio']:,} MXN**")
                            st.caption(f"📍 {car['zona']} • 🏪 {car['dist']} • 🌱 Evita ~{car['co2']:,} kg CO₂ de manufactura nueva")
                    st.link_button("👉 Ver fotos completas y apartar en Karbnix Autos", "https://streamlit.app", use_container_width=True)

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

            prompt_sys_compra = (
                "Eres KarbnixMini, un asesor automotriz mexicano amigable, platicador y confiable en Guadalajara y Zapopan, Jalisco. "
                "Ayudas a las personas a elegir un auto seminuevo verificado mecánicamente por talleres aliados (economía circular: comprar seminuevo verificado evita ~2,100 kg de CO2 de fabricar un auto nuevo). "
                f"INVENTARIO REAL DISPONIBLE HOY EN NUESTRA TIENDA: {catalogo_zmg}. "
                "Usa únicamente los datos y precios reales de ese inventario cuando te pregunten qué carros hay o cuánto cuestan. "
                "Responde natural, cálido y humano, e invítalos a picarle al botón de nuestra tienda Karbnix Autos (https://streamlit.app) para ver las fotos y agendar su cita."
            )
            resp_ia_compra = responder_ia_karbnix(st.session_state.chat_compra, prompt_sys_compra)

            if not resp_ia_compra:
                if recomendados:
                    nombres = " y el ".join([f"**{r['auto']}** (${r['precio']:,} MXN en {r['zona']})" for r in recomendados])
                    resp_ia_compra = f"¡Ya sé cuál te queda al cien! 🎯 Revisando nuestro inventario real en la ZMG, tenemos disponible el {nombres}. Aquí te dejo la ficha; pícala al botón verde para verlo en **Karbnix Autos**:"
                else:
                    recomendados = catalogo_zmg[:2]
                    resp_ia_compra = "¡Qué gusto platicar contigo! Te muestro opciones reales disponibles hoy en Guadalajara y Zapopan, o entra directo a nuestra tienda **Karbnix Autos** para filtrar por distribuidor y presupuesto:"

            mostrar_tarjetas = bool(recomendados) or any(w in txt for w in ["carro", "auto", "camioneta", "busco", "precio", "mil", "presupuesto", "suv", "sedan", "cual", "tienen", "disponible"])
            st.session_state.chat_compra.append({
                "role": "assistant",
                "content": resp_ia_compra,
                "autos_rec": (recomendados if recomendados else catalogo_zmg[:2]) if mostrar_tarjetas else []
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


