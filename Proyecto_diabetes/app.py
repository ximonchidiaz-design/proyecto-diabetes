import streamlit as st
import pandas as pd
import joblib, json
from pathlib import Path
st.set_page_config(page_title='Indicadores de diabetes',layout='wide')
st.title('Clasificador de indicadores de diabetes')
st.caption('Demostración académica. No constituye diagnóstico médico.')
root=Path(__file__).parent
@st.cache_resource
def cargar():
    return joblib.load(root/'modelo.pkl')
b=cargar()
m=json.loads((root/'metricas.json').read_text(encoding='utf-8'))[b['nombre']]
st.subheader('Modelo seleccionado: '+b['nombre'])
st.write('Exactitud:',m['exactitud'],'AUC-ROC:',m['auc'])
st.dataframe(pd.DataFrame(m['reporte']).T)
st.write('Matriz de confusión (filas reales, columnas predichas)')
st.dataframe(pd.DataFrame(m['matriz'],index=['Real 0','Real 1'],columns=['Pred. 0','Pred. 1']))
with st.form('prediccion'):
    st.subheader('Formulario de predicción')
    st.caption('Ingrese los códigos de la encuesta CDC según su diccionario de variables.')
    valores={}
    for campo, opciones in b['campos'].items():
        valores[campo]=st.selectbox(campo,opciones)
    enviar=st.form_submit_button('Predecir')
if enviar:
    p=float(b['modelo'].predict_proba(pd.DataFrame([valores]))[0,1])
    clase=int(p>=b['umbral'])
    st.write('Clase predicha:',clase,'—', 'Diabetes o prediabetes' if clase else 'Sin diabetes')
    st.write(f'Probabilidad estimada de clase 1: {p:.2%}; de clase 0: {1-p:.2%}')
    st.caption(f'Umbral de decisión: {b["umbral"]:.2f}. Probabilidades no calibradas clínicamente.')
