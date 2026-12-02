# EduFuture — Predictor de Deserción Académica

Prototipo de aplicación web desarrollado en **Python** y **Streamlit** que utiliza un modelo de Machine Learning (**XGBoost**) para predecir si un estudiante de educación online presenta riesgo de deserción académica y estimar su porcentaje de probabilidad.

---

## Estructura del repositorio

* `app.py`: Interfaz web interactiva en Streamlit conectada al modelo predictivo.
* `modelo_edufuture.json`: Modelo `XGBClassifier` entrenado y exportado en formato nativo JSON para garantizar portabilidad entre entornos (Google Colab / Windows / Nube).
* `requirements.txt`: Lista de dependencias necesarias para ejecutar el proyecto.

---

## Requisitos previos (Windows 11)

* **Python 3.10 o superior** instalado (asegurarse de marcar la opción **"Add Python to PATH"** durante la instalación).
* **Git** (opcional, para clonar el repositorio).

---

## Instalación y ejecución local (Windows 11)

1. **Clonar o descargar el repositorio:**
   ```powershell
   git clone <URL_DEL_REPOSITORIO>
   cd <NOMBRE_DE_LA_CARPETA>
   ```
   *(También puedes descargarlo desde **Code → Download ZIP** y descomprimirlo).*

2. **Abrir una terminal dentro de la carpeta del proyecto:**
   Haz clic derecho en un espacio vacío de la carpeta y selecciona **"Abrir en Terminal"** (o ábrela en VS Code).

3. **Crear un entorno virtual en una ruta corta** *(recomendado en Windows 11 para evitar errores de límite de caracteres en rutas)*:
   ```powershell
   python -m venv C:\venv_ia
   ```
   *(Si el comando `python` no es reconocido, reemplázalo por `py`).*

4. **Instalar las dependencias:**
   ```powershell
   C:\venv_ia\Scripts\python.exe -m pip install -r requirements.txt
   ```

5. **Ejecutar la aplicación web:**
   ```powershell
   C:\venv_ia\Scripts\python.exe -m streamlit run app.py
   ```
   *(Si es la primera vez que se ejecuta Streamlit y solicita un correo electrónico, presionar **Enter** para continuar).*

6. **Abrir en el navegador:**
   La aplicación se abrirá automáticamente en `http://localhost:8501`. Para detenerla, presionar `Ctrl + C` en la terminal.

---

## Variables de entrada del modelo

| Variable | Descripción | Formato |
| :--- | :--- | :--- |
| `asistencia_pct` | Porcentaje de asistencia del estudiante | Entero (0 a 100) |
| `accesos_lms_semana` | Cantidad de accesos semanales al LMS | Entero |
| `promedio_notas` | Promedio acumulado de notas | Decimal (1.0 a 7.0) |
| `asignaturas_reprobadas` | Número de asignaturas reprobadas | Entero |
| `tutorias_semestre` | Cantidad de tutorías cursadas en el semestre | Entero |
| `trabaja` | Situación laboral del estudiante | Binaria (0 = No, 1 = Sí) |

