import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from data_processor import DataAnalyzer

st.set_page_config(
    page_title="EDA Telco Churn",
    layout="wide"
)

# ---------- ESTILO ----------
st.markdown("""
<style>
[data-testid="stSidebar"] {
    background-color: #0e1117;
}

[data-testid="stSidebar"] * {
    color: white;
}

.kpi-box{
    background-color:#1f77b4;
    padding:15px;
    border-radius:10px;
    color:white;
    text-align:center;
}
</style>
""", unsafe_allow_html=True)

# ---------- SIDEBAR ----------
st.sidebar.image("logo.png", width=120)

st.sidebar.title("📊 Telco Churn EDA")

menu = st.sidebar.selectbox(
    "Menú",
    [
        "Home",
        "Carga de Datos",
        "Análisis Exploratorio",
        "Conclusiones"
    ]
)

# ---------- HOME ----------
if menu == "Home":

    st.title("📊 Análisis Exploratorio de Churn")

    st.write("""
    Esta aplicación permite realizar **Análisis Exploratorio de Datos (EDA)** 
    del dataset Telco Customer Churn.
    """)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Autor")
        st.write("Felipe Reyes")

        st.subheader("Especialización")
        st.write("Python for Analytics")

    with col2:
        st.subheader("Año")
        st.write("2026")

        st.subheader("Tecnologías")
        st.write("Python, Pandas, Streamlit, Matplotlib, Seaborn")

    st.info("El objetivo es identificar patrones asociados a la fuga de clientes.")

# ---------- CARGA DATASET ----------
elif menu == "Carga de Datos":

    st.title("📂 Carga del Dataset")

    file = st.file_uploader("Sube el archivo CSV", type=["csv"])

    if file is not None:

        df = pd.read_csv(file)

        st.success("Archivo cargado correctamente")

        st.subheader("Vista previa")

        st.dataframe(df.head())

        st.write("Dimensiones:", df.shape)

        st.session_state["df"] = df

    else:
        st.warning("Sube el dataset para continuar")

# ---------- EDA ----------
elif menu == "Análisis Exploratorio":

    if "df" not in st.session_state:

        st.warning("Primero debes cargar el dataset")

    else:

        df = st.session_state["df"]
        analyzer = DataAnalyzer(df)

        st.title("📊 Exploratory Data Analysis")

        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "1 Información",
            "2 Clasificación Variables",
            "3 Estadísticas",
            "4 Valores Faltantes",
            "5 Distribuciones",
        ])

        tab6, tab7, tab8, tab9, tab10 = st.tabs([
            "6 Variables Categóricas",
            "7 Num vs Churn",
            "8 Cat vs Churn",
            "9 Análisis Dinámico",
            "10 Hallazgos"
        ])

# ---------- ITEM 1 ----------
        with tab1:

            st.subheader("Información del Dataset")

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric("Filas", df.shape[0])

            with col2:
                st.metric("Columnas", df.shape[1])

            with col3:
                churn_rate = analyzer.churn_rate().get("Yes",0)
                st.metric("Churn %", f"{churn_rate:.2f}")

            st.write("Tipos de datos")

            st.dataframe(df.dtypes)

# ---------- ITEM 2 ----------
        with tab2:

            st.subheader("Clasificación de Variables")

            num, cat = analyzer.classify_variables()

            col1, col2 = st.columns(2)

            with col1:

                st.write("Variables Numéricas")

                st.write(num)

                st.write("Cantidad:", len(num))

            with col2:

                st.write("Variables Categóricas")

                st.write(cat)

                st.write("Cantidad:", len(cat))

# ---------- ITEM 3 ----------
        with tab3:

            st.subheader("Estadísticas Descriptivas")

            st.dataframe(analyzer.descriptive_stats())

# ---------- ITEM 4 ----------
        with tab4:

            st.subheader("Valores Faltantes")

            missing = analyzer.missing_values()

            st.dataframe(missing)

            fig, ax = plt.subplots()

            missing.plot(kind="bar", ax=ax)

            st.pyplot(fig)

# ---------- ITEM 5 ----------
        with tab5:

            st.subheader("Distribución de Variables Numéricas")

            num, cat = analyzer.classify_variables()

            variable = st.selectbox("Selecciona variable", num)

            bins = st.slider("Número de bins", 5, 50, 20)

            fig, ax = plt.subplots()

            sns.histplot(df[variable], bins=bins, kde=True, ax=ax)

            st.pyplot(fig)

# ---------- ITEM 6 ----------
        with tab6:

            st.subheader("Variables Categóricas")

            num, cat = analyzer.classify_variables()

            variable = st.selectbox("Variable categórica", cat)

            show_prop = st.checkbox("Mostrar proporciones")

            if show_prop:

                st.write(df[variable].value_counts(normalize=True))

            fig, ax = plt.subplots()

            sns.countplot(x=df[variable], ax=ax)

            plt.xticks(rotation=45)

            st.pyplot(fig)

# ---------- ITEM 7 ----------
        with tab7:

            st.subheader("MonthlyCharges vs Churn")

            fig, ax = plt.subplots()

            sns.boxplot(x="Churn", y="MonthlyCharges", data=df, ax=ax)

            st.pyplot(fig)

# ---------- ITEM 8 ----------
        with tab8:

            st.subheader("Contract vs Churn")

            fig, ax = plt.subplots()

            sns.countplot(x="Contract", hue="Churn", data=df, ax=ax)

            st.pyplot(fig)

# ---------- ITEM 9 ----------
        with tab9:

            st.subheader("Análisis Dinámico")

            num, cat = analyzer.classify_variables()

            variables = st.multiselect(
                "Selecciona variables numéricas",
                num
            )

            if variables:

                df[variables].hist(figsize=(10,6))

                st.pyplot(plt)

# ---------- ITEM 10 ----------
        with tab10:

            st.subheader("Hallazgos clave")

            st.write("""
            - Los clientes con **contratos mensuales** presentan mayor churn.
            - Los clientes con **mayores cargos mensuales** tienden a abandonar más.
            - Los clientes con **baja permanencia (tenure)** tienen mayor probabilidad de churn.
            - Los servicios adicionales como **OnlineSecurity y TechSupport** reducen churn.
            - Los contratos de **uno o dos años** muestran mayor retención.
            """)

# ---------- CONCLUSIONES ----------
elif menu == "Conclusiones":

    st.title("📌 Conclusiones del Análisis")

    st.write("""
    1️⃣ Los clientes con contratos mensuales presentan mayor tasa de abandono.

    2️⃣ Los clientes con mayor facturación mensual tienden a abandonar más.

    3️⃣ Los clientes con baja permanencia tienen mayor probabilidad de churn.

    4️⃣ Servicios adicionales ayudan a reducir la fuga.

    5️⃣ Contratos largos mejoran la retención.
    """)