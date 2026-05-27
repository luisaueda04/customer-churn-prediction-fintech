# 📊 Customer Churn Prediction for Digital Banking

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="Pandas">
  <img src="https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white" alt="Scikit-Learn">
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/Git-F05032?style=for-the-badge&logo=git&logoColor=white" alt="Git">
</p>

Este es un proyecto end-to-end de Ciencia de Datos y Machine Learning enfocado en predecir la **fuga de clientes (Churn)** en la banca digital. El objetivo principal es traducir métricas de modelado técnico en **insights de negocio accionables** para la retención y fidelización de usuarios.

---

## 🎯 Objetivos de la Semana

- [x] Configuración inicial del repositorio de GitHub
- [x] Descarga e integración del dataset real (`data/churn.csv`)
- [x] Creación de un Jupyter Notebook estructurado (`notebooks/churn_prediction.ipynb`)
- [x] Estructuración de las fases de análisis (EDA), limpieza y modelado inicial
- [x] Documentación e insights de negocio iniciales

---

## 📁 Estructura del Proyecto

La estructura del directorio local y de GitHub está organizada de la siguiente manera:

```text
Proyecto Datos_Customer Churn Prediction for Digital Banking/
├── .gitignore                     # Archivo para excluir archivos del control de versiones
├── README.md                      # Documentación del proyecto (este archivo)
├── app/
│   └── app.py                     # Aplicación del Dashboard interactivo en Streamlit
├── data/
│   └── churn.csv                  # Dataset oficial extraído de Kaggle (Telco Customer Churn)
├── notebooks/
│   ├── churn_prediction.ipynb     # Notebook principal con tu paso a paso estructurado
│   └── reference_notebook.ipynb   # Notebook de referencia y guía técnica completo
└── me.jpg                         # Imagen de perfil del autor
```

---

## 🛠️ Stack Tecnológico

El proyecto utiliza el siguiente ecosistema de herramientas:
- **Python**: Lenguaje principal de análisis.
- **Pandas & NumPy**: Procesamiento y transformación de datos.
- **Matplotlib & Seaborn**: Análisis Exploratorio Visual (EDA) y gráficos.
- **Scikit-Learn**: Entrenamiento y validación del modelo de clasificación (Regresión Logística).
- **Jupyter Notebooks**: Entorno de desarrollo para iteración rápida.
- **VS Code**: IDE principal conectado con Git.

---

## 🚀 Cómo Empezar

### 1. Requisitos Previos
Asegúrate de tener instalado Python y las librerías necesarias (`pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `streamlit`) en tu entorno de desarrollo.

### 2. Ejecutar el Dashboard Interactivo (Streamlit)
Para ver los datos y usar la calculadora predictiva:
1. Abre tu terminal en la carpeta del proyecto.
2. Ejecuta el comando:
   ```bash
   streamlit run app/app.py
   ```
3. La aplicación se abrirá automáticamente en tu navegador web.

### 3. Abrir el Notebook en VS Code
1. Abre **Visual Studio Code**.
2. Selecciona **File > Open Folder...** y abre el directorio del proyecto.
3. Abre el archivo [churn_prediction.ipynb](file:///notebooks/churn_prediction.ipynb).
4. Selecciona tu entorno de Python (donde instalaste las librerías) en la esquina superior derecha de VS Code como el **Jupyter Kernel**.
5. ¡Empieza a ejecutar las celdas una por una!

---

## 📊 Hoja de Ruta del Proyecto (Fases)

### Fase 1: Análisis Exploratorio de Datos (EDA)
- Carga de datos con Pandas (`df.head()`).
- Información estadística descriptiva (`df.info()`, `df.describe()`).
- Gráficos de distribución de variables clave (`tenure`, `MonthlyCharges`, `Contract`).
- Redacción de insights analíticos y de negocio.

### Fase 2: Preparación de Datos (Data Cleaning & Encoding)
- Tratamiento de valores faltantes y nulos en `TotalCharges`.
- Eliminación de columnas no predictivas (`customerID`).
- One-Hot Encoding de variables categóricas (conversión de texto a numérico).
- Ingeniería de características (Feature Engineering).

### Fase 3: Modelado de Machine Learning (Regresión Logística)
- División del dataset en Entrenamiento (80%) y Prueba (20%).
- Entrenamiento del modelo de regresión logística (`LogisticRegression`).
- Predicción y generación de métricas (`precision`, `recall`, `F1-score`).

### Fase 4: Interpretación e Impacto de Negocio
- Extracción de coeficientes de influencia (¿qué variables aumentan o disminuyen el riesgo de fuga?).
- Creación de planes de retención basados en datos.

### Fase 5: Dashboard Interactivo (Completado)
- Creación de una aplicación web interactiva en [app.py](file:///app/app.py) utilizando **Streamlit** para visualizar las predicciones y jugar con el modelo en tiempo real.
