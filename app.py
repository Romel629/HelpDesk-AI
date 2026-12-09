
import streamlit as st
import tensorflow as tf
import pickle
import json
import numpy as np
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Configuración de la página
st.set_page_config(
    page_title="HelpDesk AI",
    page_icon="🎧",
    layout="wide"
)

# Cargar modelo y archivos
@st.cache_resource
def cargar_recursos():
    model = tf.keras.models.load_model("modelo_helpdesk.keras")

    with open("tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)

    with open("label_encoder.pkl", "rb") as f:
        label_encoder = pickle.load(f)

    with open("config.json", "r") as f:
        config = json.load(f)

    return model, tokenizer, label_encoder, config

try:
    model, tokenizer, label_encoder, config = cargar_recursos()
    recursos_ok = True
except Exception as e:
    recursos_ok = False
    st.error(f"Error al cargar los archivos del modelo: {e}")

# Encabezado
st.title("🎧 HelpDesk AI")
st.subheader("Sistema inteligente de clasificación de tickets")
st.write(
    "Escribe tu problema o solicitud y nuestra inteligencia "
    "artificial identificará la categoría correspondiente."
)

st.divider()

# Formulario
ticket = st.text_area(
    "Describe tu problema:",
    placeholder="Ejemplo: I cannot access my bank account...",
    height=150
)

if st.button("🔍 Clasificar ticket", use_container_width=True):

    if not ticket.strip():
        st.warning("Por favor, escribe una solicitud.")

    elif recursos_ok:

        # Procesamiento del texto
        secuencia = tokenizer.texts_to_sequences([ticket])
        secuencia = pad_sequences(
            secuencia,
            maxlen=config["max_length"],
            padding="post",
            truncating="post"
        )

        # Predicción
        prediccion = model.predict(secuencia, verbose=0)
        indice = int(np.argmax(prediccion))
        confianza = float(np.max(prediccion)) * 100

        categoria = label_encoder.inverse_transform([indice])[0]

        # Resultado
        st.success("Ticket clasificado correctamente")

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Categoría identificada", categoria)

        with col2:
            st.metric("Confianza del modelo", f"{confianza:.2f}%")

        st.info(
            "El sistema ha identificado la categoría del ticket. "
            "La asignación de departamento y prioridad debe "
            "interpretarse según las reglas de atención configuradas."
        )

st.divider()

st.caption("HelpDesk AI | Proyecto académico de Inteligencia Artificial en la Nube")
