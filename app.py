import streamlit as st
import pandas as pd
from xgboost import XGBClassifier

# Configuración de la página
st.set_page_config(page_title="EduFuture - Predictor de Deserción", page_icon="🎓", layout="centered")

# Columnas en el orden exacto del entrenamiento
columnas = [
    "asistencia_pct",
    "accesos_lms_semana",
    "promedio_notas",
    "asignaturas_reprobadas",
    "tutorias_semestre",
    "trabaja"
]

# Cargar el modelo en formato nativo portable JSON
@st.cache_resource
def cargar_modelo():
    modelo_cargado = XGBClassifier()
    modelo_cargado.load_model("modelo_edufuture.json")
    return modelo_cargado

modelo = cargar_modelo()

# Encabezado
st.title("EduFuture: Predictor de Deserción Académica")
st.caption("Prototipo predictivo basado en XGBoost para la detección temprana de riesgo estudiantil.")

st.divider()

# Formulario de ingreso de datos (en 2 columnas, igual al ejemplo de la pauta)
col1, col2 = st.columns(2)

with col1:
    asistencia_pct = st.number_input("Asistencia (%)", min_value=0, max_value=100, value=70, step=1)
    promedio_notas = st.number_input("Promedio de notas (1.0 a 7.0)", min_value=1.0, max_value=7.0, value=5.0, step=0.1, format="%.1f")
    tutorias_semestre = st.number_input("Tutorías en el semestre", min_value=0, max_value=20, value=3, step=1)

with col2:
    accesos_lms_semana = st.number_input("Accesos semanales al LMS", min_value=0, max_value=50, value=10, step=1)
    asignaturas_reprobadas = st.number_input("Asignaturas reprobadas", min_value=0, max_value=10, value=1, step=1)
    trabaja_texto = st.radio("¿El estudiante trabaja?", options=["No", "Sí"], horizontal=True)

# Transformación consistente con el entrenamiento (0 = No, 1 = Sí)
trabaja = 1 if trabaja_texto == "Sí" else 0

st.write("")
if st.button("Predecir riesgo de deserción", type="primary", use_container_width=True):
    # Construir DataFrame asegurando el orden exacto de columnas del entrenamiento
    datos_entrada = pd.DataFrame([{
        "asistencia_pct": int(asistencia_pct),
        "accesos_lms_semana": int(accesos_lms_semana),
        "promedio_notas": float(promedio_notas),
        "asignaturas_reprobadas": int(asignaturas_reprobadas),
        "tutorias_semestre": int(tutorias_semestre),
        "trabaja": int(trabaja)
    }])[columnas]

    # Ejecutar predicción
    UMBRAL = 0.45
    probabilidad = float(modelo.predict_proba(datos_entrada)[0][1])
    prediccion = 1 if probabilidad >= UMBRAL else 0


    st.divider()
    st.subheader("Resultado de la predicción")

    if prediccion == 1:
        st.error(f"**¿Existe riesgo de deserción? SÍ** — Probabilidad estimada: **{probabilidad:.2%}**")
        st.info("Recomendación: Activar alerta temprana con tutoría académica y seguimiento personalizado.")
    else:
        st.success(f"**¿Existe riesgo de deserción? NO** — Probabilidad estimada de deserción: **{probabilidad:.2%}**")
        st.info("Recomendación: Mantener seguimiento académico estándar en el LMS.")

    st.progress(probabilidad, text=f"Nivel de probabilidad de deserción: {probabilidad:.2%}")