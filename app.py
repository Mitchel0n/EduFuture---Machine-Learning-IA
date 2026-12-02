# ==============================================================================
# 1. IMPORTACIONES Y CONFIGURACIÓN INICIAL
# - streamlit: framework para levantar la interfaz web directamente en Python.
# - pandas: estructura los datos ingresados en un DataFrame igual al entrenamiento.
# - XGBClassifier: clase de XGBoost para cargar y ejecutar el modelo entrenado.
# ==============================================================================
import streamlit as st
import pandas as pd
from xgboost import XGBClassifier

# Configura los parámetros base de la pestaña y el diseño antes de dibujar la UI.
st.set_page_config(
    page_title="EduFuture | Predictor de Deserción",
    layout="centered",
    initial_sidebar_state="expanded"
)

# ==============================================================================
# 2. ESTILOS VISUALES (CSS PERSONALIZADO)
# Inyecta estilos HTML/CSS para mejorar la presentación del prototipo
# (banner superior, tarjetas de alerta verde/roja y botón principal).
# ==============================================================================
st.markdown("""
<style>
    /* Fondo y tipografía general */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    /* Banner superior */
    .hero-banner {
        background: linear-gradient(135deg, #1E3A8A 0%, #2563EB 100%);
        padding: 1.8rem 2rem;
        border-radius: 14px;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 14px rgba(37, 99, 235, 0.2);
    }
    .hero-banner h1 {
        margin: 0;
        font-size: 1.85rem;
        font-weight: 700;
        color: white;
    }
    .hero-banner p {
        margin: 0.4rem 0 0 0;
        font-size: 0.98rem;
        color: #DBEAFE;
    }

    /* Tarjeta de resultado */
    .result-card-high {
        background-color: #FEF2F2;
        border-left: 6px solid #DC2626;
        padding: 1.2rem 1.5rem;
        border-radius: 10px;
        color: #7F1D1D;
        margin-top: 1rem;
    }
    .result-card-low {
        background-color: #F0FDF4;
        border-left: 6px solid #16A34A;
        padding: 1.2rem 1.5rem;
        border-radius: 10px;
        color: #14532D;
        margin-top: 1rem;
    }

    /* Botón principal */
    div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #1D4ED8 0%, #2563EB 100%);
        border: none;
        border-radius: 10px;
        padding: 0.65rem 1.2rem;
        font-weight: 600;
        font-size: 1rem;
        transition: all 0.2s ease-in-out;
    }
    div.stButton > button[kind="primary"]:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.35);
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# 3. ESQUEMA FIJO DE VARIABLES PREDICTORAS (PRÁCTICA MLOPS)
# Define el orden y nombre exacto de las 6 columnas usadas en el entrenamiento.
# Evita el error de training-serving skew (columnas desordenadas al predecir).
# ==============================================================================
columnas = [
    "asistencia_pct",
    "accesos_lms_semana",
    "promedio_notas",
    "asignaturas_reprobadas",
    "tutorias_semestre",
    "trabaja"
]

# ==============================================================================
# 4. CARGA OPTIMIZADA DEL MODELO EN FORMATO NATIVO JSON
# - @st.cache_resource: mantiene el modelo cargado en memoria caché para que no
#   se lea desde el disco cada vez que el usuario mueve un slider.
# - load_model(".json"): formato portable y seguro entre Linux (Colab) y Windows.
# ==============================================================================
@st.cache_resource
def cargar_modelo():
    modelo_cargado = XGBClassifier()
    modelo_cargado.load_model("modelo_edufuture.json")
    return modelo_cargado

modelo = cargar_modelo()

# ==============================================================================
# 5. BARRA LATERAL (SIDEBAR)
# Entrega contexto técnico del modelo y la leyenda de niveles de riesgo
# para orientar al usuario académico sin saturar la pantalla principal.
# ==============================================================================
with st.sidebar:
    st.markdown("### EduFuture Analytics")
    st.caption("Sistema de alerta temprana para carreras online.")
    st.divider()

    st.markdown("**Ficha técnica del modelo**")
    st.markdown(
        "- **Algoritmo:** XGBoost Classifier\n"
        "- **Formato:** JSON nativo\n"
        "- **Variables:** 6 predictoras\n"
        "- **Umbral de alerta:** 45%"
    )

    st.divider()
    st.markdown("**Niveles de riesgo**")
    st.markdown(
        "- 🟢 **Bajo:** < 45%\n"
        "- 🟠 **Moderado:** 45% – 74%\n"
        "- 🔴 **Crítico:** ≥ 75%"
    )

# Encabezado visual principal
st.markdown("""
<div class="hero-banner">
    <h1>EduFuture: Predictor de Deserción Académica</h1>
    <p>Ingresa los indicadores académicos del estudiante para estimar el riesgo de abandono y activar acciones preventivas.</p>
</div>
""", unsafe_allow_html=True)

# ==============================================================================
# 6. FORMULARIO DE CAPTURA DE DATOS
# Organiza las 6 variables en 2 columnas usando sliders y un selector binario.
# Los límites min_value y max_value evitan que se ingresen datos fuera de rango.
# ==============================================================================
with st.container(border=True):
    st.subheader("Datos del estudiante")
    st.caption("Completa los 6 indicadores requeridos por el modelo.")

    col1, col2 = st.columns(2, gap="medium")

    with col1:
        asistencia_pct = st.slider(
            "Asistencia a clases (%)",
            min_value=0, max_value=100, value=70, step=1
        )
        promedio_notas = st.slider(
            "Promedio de notas (1.0 a 7.0)",
            min_value=1.0, max_value=7.0, value=5.0, step=0.1, format="%.1f"
        )
        tutorias_semestre = st.slider(
            "Tutorías asistidas en el semestre",
            min_value=0, max_value=20, value=3, step=1
        )

    with col2:
        accesos_lms_semana = st.slider(
            "Accesos semanales al LMS",
            min_value=0, max_value=50, value=10, step=1
        )
        asignaturas_reprobadas = st.slider(
            "Asignaturas reprobadas",
            min_value=0, max_value=10, value=1, step=1
        )
        trabaja_texto = st.radio(
            "¿El estudiante trabaja actualmente?",
            options=["No", "Sí"],
            horizontal=True
        )

    st.write("")
    predecir = st.button(
        "Evaluar riesgo de deserción",
        type="primary",
        use_container_width=True
    )

# ==============================================================================
# 7. PREPROCESAMIENTO, INFERENCIA Y DESPLIEGUE DE RESULTADOS
# Se ejecuta únicamente cuando el usuario presiona el botón de evaluación.
# ==============================================================================
if predecir:
    # Mapeo de texto amigable ("Sí"/"No") al formato binario (1/0) del entrenamiento
    trabaja = 1 if trabaja_texto == "Sí" else 0

    # Construcción del DataFrame forzando tipos de dato (int/float) y el orden exacto [columnas]
    datos_entrada = pd.DataFrame([{
        "asistencia_pct": int(asistencia_pct),
        "accesos_lms_semana": int(accesos_lms_semana),
        "promedio_notas": float(promedio_notas),
        "asignaturas_reprobadas": int(asignaturas_reprobadas),
        "tutorias_semestre": int(tutorias_semestre),
        "trabaja": int(trabaja)
    }])[columnas]

    # Inferencia con umbral ajustado (0.45 en lugar de 0.50):
    # - predict_proba()[0][1] extrae la probabilidad de pertenecer a la clase 1 (riesgo).
    # - Bajar el umbral a 45% prioriza el Recall (detectar a tiempo a quien puede desertar).
    UMBRAL = 0.45
    probabilidad = float(modelo.predict_proba(datos_entrada)[0][1])
    prediccion = 1 if probabilidad >= UMBRAL else 0

    # Clasificación visual en 3 niveles para priorizar recursos de tutoría
    if probabilidad >= 0.75:
        nivel = "🔴 Crítico"
    elif probabilidad >= UMBRAL:
        nivel = "🟠 Moderado"
    else:
        nivel = "🟢 Bajo"

    # Presentación ejecutiva de resultados: métricas, barra de progreso y recomendación
    st.write("")
    with st.container(border=True):
        st.subheader("Resultado de la evaluación")

        # Tres tarjetas de métricas
        m1, m2, m3 = st.columns(3)
        m1.metric("¿Riesgo de deserción?", "SÍ" if prediccion == 1 else "NO")
        m2.metric("Probabilidad estimada", f"{probabilidad:.1%}")
        m3.metric("Nivel de alerta", nivel)

        st.progress(probabilidad, text=f"Índice de probabilidad de deserción: {probabilidad:.2%}")

        if prediccion == 1:
            st.markdown(f"""
            <div class="result-card-high">
                <strong>⚠️ Alerta temprana activada (Probabilidad: {probabilidad:.2%})</strong><br>
                Se recomienda asignar acompañamiento personalizado, agendar una sesión de tutoría académica y revisar la carga horaria del estudiante.
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-card-low">
                <strong>✅ Sin riesgo significativo de deserción (Probabilidad: {probabilidad:.2%})</strong><br>
                El estudiante presenta indicadores estables. Se sugiere mantener el seguimiento habitual dentro de la plataforma LMS.
            </div>
            """, unsafe_allow_html=True)