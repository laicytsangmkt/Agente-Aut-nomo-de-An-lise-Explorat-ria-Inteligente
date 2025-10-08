import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def contar_valores_unicos(df: pd.DataFrame, coluna: str):
    """
    Conta e exibe a frequência de cada valor único em uma coluna.
    """
    if coluna not in df.columns:
        st.error(f"Erro: A coluna '{coluna}' não foi encontrada.")
        return
    
    counts = df[coluna].value_counts()
    st.write(f"Contagem de valores na coluna '{coluna}':")
    st.dataframe(counts)

def gerar_histograma(df: pd.DataFrame, coluna: str):
    """
    Gera um histograma de uma coluna numérica.
    """
    if coluna not in df.columns or not pd.api.types.is_numeric_dtype(df[coluna]):
        st.error(f"Erro: A coluna '{coluna}' não é numérica ou não foi encontrada.")
        return
    
    st.subheader(f"Distribuição de {coluna}")
    fig, ax = plt.subplots()
    ax.hist(df[coluna].dropna(), bins=20, edgecolor='black')
    ax.set_title(f"Distribuição de {coluna}")
    st.pyplot(fig)