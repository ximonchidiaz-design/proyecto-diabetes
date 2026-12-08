
import streamlit as st
import pandas as pd
import joblib
import json
from pathlib import Path

st.set_page_config(
    page_title="Indicadores de diabetes",
    layout="wide"
)

st.title("Clasificador de indicadores de diabetes")
st.caption("Demostración académica. No constituye un diagnóstico médico.")

root = Path(__file__).parent

@st.cache_resource
def cargar():
    return joblib.load(root / "modelo.pkl")

b = cargar()

m = json.loads(
    (root / "metricas.json").read_text(encoding="utf-8")
)[b["nombre"]]

st.subheader("Modelo seleccionado: Gradient Boosting")

col1, col2 = st.columns(2)
col1.metric("Exactitud", f"{m['exactitud']:.2%}")
col2.metric("AUC-ROC", f"{m['auc']:.4f}")

tabla = pd.DataFrame(m["reporte"]).T

tabla = tabla.rename(
    columns={
        "precision": "Precisión",
        "recall": "Sensibilidad",
        "f1-score": "Puntuación F1",
        "support": "Cantidad"
    },
    index={
        "0": "Sin diabetes",
        "1": "Diabetes o prediabetes",
        "accuracy": "Exactitud",
        "macro avg": "Promedio macro",
        "weighted avg": "Promedio ponderado"
    }
)

st.subheader("Métricas del modelo")
st.dataframe(tabla.drop(index="Exactitud", errors="ignore"))

st.subheader("Matriz de confusión")

st.dataframe(pd.DataFrame(
    m["matriz"],
    index=["Real: Sin diabetes", "Real: Diabetes o prediabetes"],
    columns=["Predicción negativa", "Predicción positiva"]
))

# Traducción de los atributos
nombres = {
    "HighBP": "Presión arterial alta",
    "HighChol": "Colesterol alto",
    "CholCheck": "Control de colesterol en los últimos 5 años",
    "BMI": "Índice de masa corporal (IMC)",
    "Smoker": "¿Ha fumado al menos 100 cigarrillos en su vida?",
    "Stroke": "Antecedentes de accidente cerebrovascular",
    "HeartDiseaseorAttack": "Enfermedad cardíaca o infarto",
    "PhysActivity": "Actividad física en los últimos 30 días",
    "Fruits": "Consumo diario de frutas",
    "Veggies": "Consumo diario de verduras",
    "HvyAlcoholConsump": "Consumo elevado de alcohol",
    "AnyHealthcare": "Cobertura de salud",
    "NoDocbcCost": "¿Evitó consultar al médico por su costo?",
    "GenHlth": "Estado general de salud",
    "MentHlth": "Días de mala salud mental (últimos 30 días)",
    "PhysHlth": "Días de mala salud física (últimos 30 días)",
    "DiffWalk": "Dificultad para caminar o subir escaleras",
    "Sex": "Sexo",
    "Age": "Rango de edad",
    "Education": "Nivel educativo",
    "Income": "Ingresos anuales del hogar (USD)"
}

binarias = {
    "HighBP", "HighChol", "CholCheck",
    "Smoker", "Stroke", "HeartDiseaseorAttack",
    "PhysActivity", "Fruits", "Veggies",
    "HvyAlcoholConsump", "AnyHealthcare",
    "NoDocbcCost", "DiffWalk"
}

edades = {
    1: "18 a 24 años",
    2: "25 a 29 años",
    3: "30 a 34 años",
    4: "35 a 39 años",
    5: "40 a 44 años",
    6: "45 a 49 años",
    7: "50 a 54 años",
    8: "55 a 59 años",
    9: "60 a 64 años",
    10: "65 a 69 años",
    11: "70 a 74 años",
    12: "75 a 79 años",
    13: "80 años o más"
}

salud = {
    1: "Excelente",
    2: "Muy buena",
    3: "Buena",
    4: "Regular",
    5: "Mala"
}

educacion = {
    1: "Sin escolaridad o jardín infantil",
    2: "Primero a octavo grado",
    3: "Enseñanza media incompleta",
    4: "Enseñanza media completa",
    5: "Educación superior incompleta o técnica",
    6: "Educación universitaria completa (4 años o más)"
}

ingresos = {
    1: "Menos de $10.000",
    2: "$10.000 a $14.999",
    3: "$15.000 a $19.999",
    4: "$20.000 a $24.999",
    5: "$25.000 a $34.999",
    6: "$35.000 a $49.999",
    7: "$50.000 a $74.999",
    8: "$75.000 o más"
}

def traducir(campo, valor):
    if campo in binarias:
        return "Sí" if valor == 1 else "No"

    if campo == "Sex":
        return "Masculino" if valor == 1 else "Femenino"

    if campo == "Age":
        return edades.get(valor, str(valor))

    if campo == "GenHlth":
        return salud.get(valor, str(valor))

    if campo == "Education":
        return educacion.get(valor, str(valor))

    if campo == "Income":
        return ingresos.get(valor, str(valor))

    return str(valor)

# Formulario
with st.form("prediccion"):
    st.subheader("Formulario de predicción")
    st.write("Complete los siguientes antecedentes.")

    valores = {}

    for campo, opciones in b["campos"].items():
        valores[campo] = st.selectbox(
            nombres.get(campo, campo),
            opciones,
            format_func=lambda v, c=campo: traducir(c, v)
        )

    enviar = st.form_submit_button("Realizar predicción")

if enviar:
    entrada = pd.DataFrame([valores])

    p = float(
        b["modelo"].predict_proba(entrada)[0, 1]
    )

    clase = int(p >= b["umbral"])

    st.subheader("Resultado de la predicción")

    if clase == 1:
        st.warning("Clase 1: Se recomienda evaluación preventiva.")
    else:
        st.success("Clase 0: Clasificación negativa.")

    col1, col2 = st.columns(2)

    col1.metric("Probabilidad estimada de clase 1", f"{p:.2%}")
    col2.metric("Probabilidad estimada de clase 0", f"{1-p:.2%}")

    st.caption(f"Umbral de decisión: {b['umbral']:.2%}")
    st.caption("Probabilidades no calibradas clínicamente. Este resultado no reemplaza un examen médico.")
