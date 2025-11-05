import streamlit as st
import easyocr
from dotenv import load_dotenv
import os
from groq import Groq
from huggingface_hub import InferenceClient
from PIL import Image
import io
import numpy as np 

# --- CONFIGURACIÓN DEL ENTORNO Y CLAVES ---
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
HUGGINGFACE_API_KEY = os.getenv("HUGGINGFACE_API_KEY")

st.set_page_config(page_title="Taller IA: OCR + LLM", layout="wide")
st.title(" Taller IA: Aplicación Multimodal con OCR y LLMs")
st.markdown("Integre Visión Artificial (EasyOCR) y Modelos de Lenguaje (GROQ/Hugging Face) para procesar texto de imágenes.")

# Inicializa el estado para guardar el texto extraído entre interacciones
if 'extracted_text' not in st.session_state:
    st.session_state['extracted_text'] = ""

# --- MÓDULO 1: LECTOR DE IMÁGENES (OCR) ---

st.header("1. Lector de Imágenes (OCR)")
st.caption("Extrae automáticamente el texto de la imagen subida.")

uploaded_file = st.file_uploader(
    "Sube una imagen (PNG, JPG, JPEG)",
    type=["png", "jpg", "jpeg"]
)

# Carga el Modelo OCR con Caché para que solo se cargue una vez
@st.cache_resource
def load_ocr_model():
    """Instancia el lector de EasyOCR y lo cachea para carga única."""
    return easyocr.Reader(['en', 'es'])

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file)
        st.image(image, caption="Imagen Subida", use_container_width=True)

        # Convierte la imagen a RGB (a veces necesario)
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Convierte la imagen a un array de NumPy (formato compatible)
        img_np_array = np.array(image)
        
        reader = load_ocr_model()
        with st.spinner("Extrayendo texto con EasyOCR..."):
            results = reader.readtext(img_np_array, detail=0)
            text_result = "\n".join(results)

        # Guarda el texto extraído en el estado de la sesión
        st.session_state['extracted_text'] = text_result
        st.subheader("Texto Extraído por OCR:")
        st.text_area(
            "Texto completo:",
            st.session_state['extracted_text'],
            height=300
        )

    except Exception as e:
        st.error(f"Error al procesar la imagen con OCR: {e}")

if not st.session_state['extracted_text']:
    st.info("Sube una imagen para extraer el texto y habilitar la sección del LLM.")
    
st.markdown("---")


# --- MÓDULO 2 & 3: CONEXIÓN CON LLM ---

st.header("2.  Análisis con Modelo de Lenguaje (LLM)")

llm_provider = st.radio(
    "Elige el Proveedor de LLM:",
    ("GROQ", "Hugging Face"),
    horizontal=True
)

if not st.session_state['extracted_text']:
    st.warning("Elige un proveedor y sube una imagen primero.")
else:
    temperature = st.slider(
        "Temperature (Creatividad - 0.0 es Determinista, 2.0 es Creativo):",
        min_value=0.0, max_value=2.0, value=0.7, step=0.05
    )
    max_tokens = st.slider(
        "Max Tokens (Longitud Máxima de la Respuesta):",
        min_value=100, max_value=4096, value=2048, step=100
    )

    if llm_provider == "GROQ":
        groq_model = st.selectbox(
            "Selecciona el Modelo de GROQ:",
            (
                "groq/compound-mini", "groq/compound"
            ) 
        )
        
        task = st.selectbox(
            "Elige una Tarea a Realizar:",
            ("Resumir en 3 puntos clave", "Identificar las entidades principales", "Traducir al inglés", "Análisis de Sentimiento", "Generar un título corto")
        )

    elif llm_provider == "Hugging Face":
        st.markdown(
            """
            > **Nota sobre Hugging Face:** Para esta integración, usaremos la tarea de **Summarization** de la API de Inferencia.
            """
        )
        task = "Resumir el texto" 

    
    if st.button(" Analizar Texto"):
        if not GROQ_API_KEY and llm_provider == "GROQ":
            st.error("Por favor, configura la clave `GROQ_API_KEY` en tu archivo `.env`.")
        elif not HUGGINGFACE_API_KEY and llm_provider == "Hugging Face":
            st.error("Por favor, configura la clave `HUGGINGFACE_API_KEY` en tu archivo `.env`.")
        else:
            with st.spinner(f"El LLM está procesando ({llm_provider})..."):
                
                llm_output = ""
                
                if llm_provider == "GROQ":
                    client = Groq(api_key=GROQ_API_KEY)
                    
                    system_prompt = f"Tu objetivo es realizar la siguiente tarea: '{task}'. El texto a analizar se te proporcionará a continuación. Responde de forma concisa y directa, siguiendo las instrucciones de la tarea."
                    user_prompt = f"Texto a analizar:\n\n---\n\n{st.session_state['extracted_text']}"
                    
                    try:
                        chat_completion = client.chat.completions.create(
                            messages=[
                                {"role": "system", "content": system_prompt},
                                {"role": "user", "content": user_prompt}
                            ],
                            model=groq_model,
                            temperature=temperature,
                            max_tokens=max_tokens
                        )
                        llm_output = chat_completion.choices[0].message.content
                    except Exception as e:
                        st.error(f"Error al llamar a la API de GROQ: {e}")
                
                elif llm_provider == "Hugging Face":
                    client = InferenceClient(token=HUGGINGFACE_API_KEY)
                    
                    try:
                        response = client.summarization(
                            st.session_state['extracted_text'],
                            model="facebook/bart-large-cnn"
                        )
                        
                        llm_output = response[0]['summary_text']
                        st.warning("Advertencia: El parámetro Temperature no aplica a la tarea de Summarization en la API de Inferencia de Hugging Face.")
                    except Exception as e:
                        st.error(f"Error al llamar a la API de Hugging Face: {e}. Por favor, asegúrate de que tu clave es correcta.")

                if llm_output:
                    st.subheader(f"Resultado del LLM ({llm_provider}):")
                    st.markdown(llm_output)


st.markdown("---")
st.header("3.  Puntos de Discusión y Reflexión Final")
st.markdown("Una vez que la aplicación esté funcionando, analice y debata los puntos del documento.")
with st.expander("1. ¿Qué diferencias de velocidad noté entre GROQ y Hugging Face?"):
    st.markdown("""
    ¡La diferencia es gigante!
    
    * **GROQ:** Es increíblemente rápido. En cuanto le das al botón, la respuesta aparece casi al instante.
    * **Hugging Face:** Se toma su tiempo. A veces me tocó esperar varios segundos, sobre todo la primera vez que lo usaba después de un rato.

    **¿Por qué creo que pasa esto?**
    
    Por lo que estuve investigando, GROQ usa un hardware especial (creo que lo llaman LPU) que está hecho solo para que los modelos de lenguaje respondan súper rápido.

    En cambio, la API gratuita de Hugging Face es un servicio compartido. Es como si el modelo estuviera "dormido" si nadie lo ha usado en un rato, y nuestra solicitud tiene que esperar a que "despierte". Para probar cosas está bien, pero si quisiera hacer una app de verdad, Groq gana de lejos en velocidad.
    """)

with st.expander("2. ¿Cómo afecta el cambio de 'temperature' a las respuestas?"):
    st.markdown("""
    Jugar con el slider de temperature fue de lo más interesante. En resumen, es como una perilla de "creatividad" o "locura" para el modelo.

    * **Si pones la Temperatura baja (cerca de 0.0):**
        * El modelo se va a la segura. Da respuestas muy predecibles, directas y un poco "aburridas".
        * Me parece perfecto para tareas serias, como resumir un documento legal o traducir algo, donde no quieres sorpresas.

    * **Si subes la Temperatura (más cerca de 2.0):**
        * ¡Se vuelve mucho más creativo! Empieza a usar palabras menos comunes y las respuestas son más inesperadas.
        * A veces se pone un poco raro y puede decir cosas que no tienen tanto sentido, pero es genial si le pides que escriba algo desde cero o te dé ideas.
    """)

with st.expander("3. ¿Qué tan importante fue la calidad del OCR para el LLM?"):
    st.markdown("""
    Me di cuenta de que es **lo más importante de toda la aplicación**.
    
    El LLM (sea Groq o Hugging Face) nunca llega a "ver" la imagen. Solo puede leer el texto que EasyOCR (el OCR) le pasa.
    
    Si el OCR lee mal la imagen (por ejemplo, si subí una foto borrosa y confundió una "o" con un "0" o un "1" con una "l"), el LLM recibe un texto lleno de errores.
    
    Es el típico caso de "basura entra, basura sale". Si el texto que extraje es malo, el resumen o la traducción que hace el LLM también será malo, por más inteligente que sea el modelo. Toda la app depende de que el primer paso (el OCR) salga bien.
    """)

with st.expander("4. ¿Qué otras tareas se podrían integrar?"):
    st.markdown("""
    ¡Ahora que tenemos el texto, se podrían hacer muchísimas cosas!
    
    Se me ocurre que podríamos añadir más opciones al *selectbox* de "Tareas", por ejemplo:

    * **Encontrar "entidades":** Una tarea que le pida "dime todas las personas, empresas o lugares que aparecen en el texto".
    * **Cambiar el tono:** Pedirle que "convierta este texto en un email formal" o al revés, "explica esto como si fuera para un niño".
    * **Extraer datos de facturas:** Si la imagen es una factura, sería genial tener una tarea que saque solo el "Total a pagar", la "Fecha" y el "NIT".
    * **Sacar palabras clave:** Una tarea simple que nos dé "las 5 palabras más importantes" del texto para saber de qué trata rápido.
    """)