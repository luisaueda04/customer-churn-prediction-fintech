import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression

# 1. Configuración de página de Streamlit
st.set_page_config(
    page_title="Churn Digital Bank Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Estilo CSS personalizado para apariencia Premium
st.markdown("""
<style>
    /* Estilos Generales */
    .main {
        background-color: #f8f9fa;
    }
    h1, h2, h3 {
        color: #0d233a;
        font-family: 'Outfit', 'Inter', sans-serif;
    }
    
    /* Tarjetas de Métricas */
    .metric-card {
        background-color: #ffffff;
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
        border-left: 5px solid #2b5c8f;
        margin-bottom: 20px;
    }
    .metric-card.churn {
        border-left-color: #d9534f;
    }
    .metric-card.money {
        border-left-color: #5cb85c;
    }
    .metric-card.tenure {
        border-left-color: #f0ad4e;
    }
    .metric-title {
        font-size: 14px;
        color: #6c757d;
        font-weight: 600;
        text-transform: uppercase;
        margin-bottom: 5px;
    }
    .metric-value {
        font-size: 28px;
        color: #2b2b2b;
        font-weight: 700;
    }
    
    /* Indicador de Alerta de Riesgo */
    .risk-banner {
        padding: 24px;
        border-radius: 12px;
        color: white;
        font-weight: bold;
        margin-bottom: 25px;
        box-shadow: 0 4px 10px rgba(0,0,0,0.1);
    }
    .risk-high {
        background: linear-gradient(135deg, #d9534f, #c9302c);
    }
    .risk-medium {
        background: linear-gradient(135deg, #f0ad4e, #ec971f);
    }
    .risk-low {
        background: linear-gradient(135deg, #5cb85c, #449d44);
    }
    
    /* Contenedor de Recomendaciones */
    .rec-box {
        background-color: #f0f4f8;
        border: 1px solid #d0e0f0;
        border-radius: 10px;
        padding: 20px;
        margin-top: 15px;
    }
    .rec-title {
        color: #0c3e66;
        font-weight: 700;
        margin-bottom: 10px;
        display: flex;
        align-items: center;
    }
</style>
""", unsafe_allow_html=True)

# 2. Cargar Dataset y Entrenar Modelo
@st.cache_resource
def load_data_and_train_model():
    # Leer el archivo churn.csv
    df = pd.read_csv('data/churn.csv')
    
    # Limpieza
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'].str.strip(), errors='coerce')
    df = df.dropna()
    
    df_clean = df.copy()
    
    # Preparar datos para el modelo
    if 'customerID' in df.columns:
        df = df.drop(columns=['customerID'])
    
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
    
    # Codificación de variables categóricas (One-Hot Encoding)
    categorical_cols = df.select_dtypes(include=['object']).columns
    df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
    
    # Definir X e y
    X = df_encoded.drop('Churn', axis=1)
    y = df_encoded['Churn']
    
    # Entrenar Regresión Logística
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X, y)
    
    # Guardar las columnas resultantes del encoding
    feature_names = list(X.columns)
    
    return model, feature_names, df_clean

# Cargar recursos
model, feature_names, df_clean = load_data_and_train_model()

# 3. Título de la Aplicación
st.title("📊 Churn Predictor & Analytics Dashboard")
st.subheader("Plataforma de Inteligencia de Clientes para Banca Digital")

# Crear las Pestañas
tab1, tab2 = st.tabs(["📈 Dashboard General & EDA", "🔮 Calculadora de Riesgo (Simulador)"])

# ================= TAB 1: DASHBOARD GENERAL & EDA =================
with tab1:
    st.markdown("### Resumen Ejecutivo e Indicadores Clave")
    
    # Métricas principales
    total_customers = df_clean.shape[0]
    churn_rate = (df_clean['Churn'].value_counts(normalize=True).get('Yes', 0) * 100)
    avg_monthly = df_clean['MonthlyCharges'].mean()
    avg_tenure = df_clean['tenure'].mean()
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Clientes Totales</div>
            <div class="metric-value">{total_customers:,}</div>
        </div>
        """, unsafe_allow_html=True)
        
    with col2:
        st.markdown(f"""
        <div class="metric-card churn">
            <div class="metric-title">Tasa de Fuga (Churn)</div>
            <div class="metric-value">{churn_rate:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)
        
    with col3:
        st.markdown(f"""
        <div class="metric-card money">
            <div class="metric-title">Cargos Mensuales Promedio</div>
            <div class="metric-value">${avg_monthly:.2f}</div>
        </div>
        """, unsafe_allow_html=True)
        
    with col4:
        st.markdown(f"""
        <div class="metric-card tenure">
            <div class="metric-title">Antigüedad Promedio</div>
            <div class="metric-value">{avg_tenure:.1f} meses</div>
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown("---")
    st.markdown("### Análisis Exploratorio de Variables Críticas (EDA)")
    
    row2_col1, row2_col2 = st.columns(2)
    
    with row2_col1:
        st.markdown("#### Distribución de Fuga (Churn)")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.countplot(x='Churn', data=df_clean, palette=['#4e84b4', '#d9534f'], ax=ax)
        ax.set_xlabel("Fuga (Churn)")
        ax.set_ylabel("Número de Clientes")
        st.pyplot(fig)
        
        st.info("**Insight de Negocio:** Se observa un desbalance importante. Aproximadamente el 26.5% de los clientes se fugan de la entidad, lo cual representa una oportunidad significativa para aplicar políticas de retención focalizadas.")
        
    with row2_col2:
        st.markdown("#### Tasa de Fuga por Tipo de Contrato")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.countplot(x='Contract', hue='Churn', data=df_clean, palette=['#4e84b4', '#d9534f'], ax=ax)
        ax.set_xlabel("Tipo de Contrato")
        ax.set_ylabel("Cantidad de Clientes")
        ax.legend(title="¿Se fugó?")
        st.pyplot(fig)
        
        st.info("**Insight de Negocio:** Los clientes con contrato de mes a mes (Month-to-month) tienen un volumen de fuga alarmante en comparación con los contratos a largo plazo (1 o 2 años). Incentivar la migración a contratos anuales es clave.")

    st.markdown("---")
    row3_col1, row3_col2 = st.columns(2)
    
    with row3_col1:
        st.markdown("#### Antigüedad (Tenure) vs Churn")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.boxplot(x='Churn', y='tenure', data=df_clean, palette=['#4e84b4', '#d9534f'], ax=ax)
        ax.set_xlabel("Churn")
        ax.set_ylabel("Meses de Antigüedad (Tenure)")
        st.pyplot(fig)
        
        st.info("**Insight de Negocio:** La mediana de antigüedad de los clientes que se fugan es notablemente baja (menos de 15 meses). Los primeros meses del ciclo de vida del cliente son los más críticos para asegurar la lealtad.")

    with row3_col2:
        st.markdown("#### Cargos Mensuales (Monthly Charges) vs Churn")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.boxplot(x='Churn', y='MonthlyCharges', data=df_clean, palette=['#4e84b4', '#d9534f'], ax=ax)
        ax.set_xlabel("Churn")
        ax.set_ylabel("Cargos Mensuales ($)")
        st.pyplot(fig)
        
        st.info("**Insight de Negocio:** Los clientes que cancelaron el servicio tienden a presentar cargos mensuales medianamente más elevados. Los clientes con facturas más altas son más sensibles a ofertas de la competencia.")

# ================= TAB 2: CALCULADORA DE RIESGO DE FUGA =================
with tab2:
    st.markdown("### Simulador de Fuga de Clientes en Tiempo Real")
    st.write("Configura el perfil del cliente en el panel izquierdo para calcular su probabilidad de fuga inmediata.")
    
    # Barra lateral de inputs
    st.sidebar.header("📝 Perfil del Cliente")
    
    # Inputs Numéricos
    tenure_input = st.sidebar.slider("Antigüedad (Meses)", min_value=0, max_value=72, value=12, step=1)
    monthly_charges_input = st.sidebar.slider("Cargos Mensuales ($)", min_value=18, max_value=120, value=70, step=1)
    total_charges_input = st.sidebar.slider("Cargos Totales Acumulados ($)", min_value=18, max_value=8600, value=tenure_input * monthly_charges_input, step=10)
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Configuración de Servicios")
    
    # Inputs Categóricos
    contract_input = st.sidebar.selectbox("Tipo de Contrato", ["Month-to-month", "One year", "Two year"])
    internet_input = st.sidebar.selectbox("Servicio de Internet", ["DSL", "Fiber optic", "No"])
    tech_support_input = st.sidebar.selectbox("Soporte Técnico Adicional", ["No", "Yes", "No internet service"])
    security_input = st.sidebar.selectbox("Seguridad Online", ["No", "Yes", "No internet service"])
    backup_input = st.sidebar.selectbox("Respaldo Online (Backup)", ["No", "Yes", "No internet service"])
    billing_input = st.sidebar.selectbox("Facturación Electrónica (Paperless)", ["Yes", "No"])
    payment_input = st.sidebar.selectbox("Método de Pago", [
        "Electronic check", 
        "Mailed check", 
        "Bank transfer (automatic)", 
        "Credit card (automatic)"
    ])
    
    # Variables de control adicionales para coincidir con el modelo
    gender_input = st.sidebar.selectbox("Género", ["Female", "Male"])
    partner_input = st.sidebar.selectbox("¿Tiene Pareja? (Partner)", ["Yes", "No"])
    dependents_input = st.sidebar.selectbox("¿Tiene Dependientes?", ["Yes", "No"])
    phone_input = st.sidebar.selectbox("Servicio de Teléfono", ["Yes", "No"])
    multiple_lines_input = st.sidebar.selectbox("Líneas Múltiples", ["No phone service", "No", "Yes"])
    device_protection_input = st.sidebar.selectbox("Protección de Dispositivo", ["No", "Yes", "No internet service"])
    streaming_tv_input = st.sidebar.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
    streaming_movies_input = st.sidebar.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
    senior_citizen_input = st.sidebar.selectbox("¿Es Adulto Mayor?", ["0", "1"])
    
    # --- CÓDIGO DE PREPARACIÓN DE PREDICCIÓN ---
    # Creamos un registro base con ceros
    input_dict = {feat: 0 for feat in feature_names}
    
    # Asignamos numéricos
    input_dict['tenure'] = tenure_input
    input_dict['MonthlyCharges'] = monthly_charges_input
    input_dict['TotalCharges'] = total_charges_input
    input_dict['SeniorCitizen'] = int(senior_citizen_input)
    
    # Mapeo de variables categóricas (usando get_dummies logic - drop_first=True)
    def set_dummy(column, value):
        dummy_name = f"{column}_{value}"
        if dummy_name in input_dict:
            input_dict[dummy_name] = 1
            
    # Género (dropped first: Female)
    set_dummy('gender', gender_input)
    # Partner (dropped first: No)
    set_dummy('Partner', partner_input)
    # Dependents (dropped first: No)
    set_dummy('Dependents', dependents_input)
    # PhoneService (dropped first: No)
    set_dummy('PhoneService', phone_input)
    # MultipleLines (dropped first: No)
    set_dummy('MultipleLines', multiple_lines_input)
    # InternetService (dropped first: DSL)
    set_dummy('InternetService', internet_input)
    # OnlineSecurity (dropped: No)
    set_dummy('OnlineSecurity', security_input)
    # OnlineBackup (dropped: No)
    set_dummy('OnlineBackup', backup_input)
    # DeviceProtection (dropped: No)
    set_dummy('DeviceProtection', device_protection_input)
    # TechSupport (dropped: No)
    set_dummy('TechSupport', tech_support_input)
    # StreamingTV (dropped: No)
    set_dummy('StreamingTV', streaming_tv_input)
    # StreamingMovies (dropped: No)
    set_dummy('StreamingMovies', streaming_movies_input)
    # Contract (dropped: Month-to-month)
    set_dummy('Contract', contract_input)
    # PaperlessBilling (dropped: No)
    set_dummy('PaperlessBilling', billing_input)
    # PaymentMethod (dropped: Bank transfer)
    set_dummy('PaymentMethod', payment_input)
    
    # Crear DataFrame de un registro y predecir
    input_df = pd.DataFrame([input_dict])
    
    # Garantizar el orden de las columnas coincida con el modelo
    input_df = input_df[feature_names]
    
    # Realizar predicción de probabilidad
    probabilidad_fuga = model.predict_proba(input_df)[0][1] * 100
    
    # Determinar categoría de riesgo
    if probabilidad_fuga >= 60:
        risk_class = "risk-high"
        risk_label = "RIESGO ALTO"
        risk_color = "#d9534f"
    elif probabilidad_fuga >= 30:
        risk_class = "risk-medium"
        risk_label = "RIESGO MEDIO"
        risk_color = "#f0ad4e"
    else:
        risk_class = "risk-low"
        risk_label = "RIESGO BAJO"
        risk_color = "#5cb85c"
        
    # Mostrar resultados en la pantalla principal
    st.markdown("### Probabilidad de Fuga Estimada")
    
    st.markdown(f"""
    <div class="risk-banner {risk_class}">
        <span style="font-size: 20px;">Estado del Cliente: <strong>{risk_label}</strong></span><br>
        <span style="font-size: 36px;">{probabilidad_fuga:.1f}%</span> de probabilidad de Churn
    </div>
    """, unsafe_allow_html=True)
    
    # Barra de progreso visual
    st.progress(probabilidad_fuga / 100)
    
    # Plan de acción personalizado según los inputs
    st.markdown("---")
    st.markdown("### 💡 Plan de Acción y Recomendaciones de Retención")
    
    recomms = []
    
    # Regla de contrato
    if contract_input == "Month-to-month":
        recomms.append("📌 **Migración de Contrato**: El cliente está en un contrato de mes a mes. Ofrecer un descuento del 10% si migra a un contrato de 1 o 2 años para asegurar su permanencia.")
        
    # Regla de soporte técnico
    if tech_support_input == "No" and internet_input != "No":
        recomms.append("📌 **Venta Cruzada de Soporte Técnico**: El cliente no tiene soporte técnico contratado. Proporcionar un mes gratis de soporte técnico. Los datos demuestran que los clientes con soporte técnico tienen menor tasa de fuga.")
        
    # Regla de cargos mensuales altos y antigüedad baja
    if monthly_charges_input > 75 and tenure_input < 12:
        recomms.append("📌 **Sensibilidad de Precio (Cliente Nuevo)**: Cliente nuevo con facturas muy altas. Ofrecer un bono de fidelidad o plan de descuento temporal en su factura mensual para evitar la deserción temprana.")
        
    # Regla de seguridad online
    if security_input == "No" and internet_input != "No":
        recomms.append("📌 **Fidelización con Seguridad Online**: Regalar un paquete básico de Seguridad Online para incrementar el valor percibido del servicio de internet.")

    # Regla general si el riesgo es alto
    if probabilidad_fuga >= 60:
        recomms.append("🚨 **Contacto Prioritario**: El riesgo es crítico. Se recomienda que un ejecutivo de cuentas de alta prioridad (VIP) llame al cliente en las próximas 48 horas para escuchar sus necesidades y ofrecerle una solución personalizada.")
    elif probabilidad_fuga < 30:
        recomms.append("✅ **Cliente Saludable**: Mantener la comunicación estándar. Ofrecer programas de recompensa por lealtad para seguir fomentando la retención.")
        
    # Renderizar recomendaciones
    st.markdown('<div class="rec-box">', unsafe_allow_html=True)
    st.markdown('<div class="rec-title">📋 Acciones Estratégicas para el Gestor del Banco:</div>', unsafe_allow_html=True)
    for rec in recomms:
        st.write(rec)
    st.markdown('</div>', unsafe_allow_html=True)

# 4. Footer descriptivo
st.markdown("---")
st.markdown("<p style='text-align: center; color: #888;'>Desarrollado en colaboración con Antigravity AI para el Proyecto Customer Churn Prediction en Digital Banking.</p>", unsafe_allow_html=True)
