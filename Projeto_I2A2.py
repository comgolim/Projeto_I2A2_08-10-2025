import streamlit as st
import pandas as pd
import os
import zipfile
import matplotlib.pyplot as plt
from io import StringIO

# Importações necessárias do LangChain e Google
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_experimental.agents import create_pandas_dataframe_agent

# --- Configuração da Página do Streamlit ---
st.set_page_config(
    page_title="Analisador de CSV com Gemini",
    page_icon="🤖",
    layout="wide"
)

# --- Barra Lateral com Controles ---
with st.sidebar:
    st.header("Configurações da Análise")
    
    # Checkboxes para controlar as funcionalidades
    use_cache = st.checkbox("Performance (Cache)", value=True, help="Ative para carregar os dados mais rápido em execuções repetidas do mesmo arquivo.")
    show_initial_analysis = st.checkbox("Análise Inicial", value=True, help="Mostra as dimensões, valores nulos e uma amostra dos dados.")
    show_history = st.checkbox("Histórico", value=True, help="Exibe o histórico de perguntas e respostas da sessão atual.")

# --- Funções de Carregamento de Dados ---
# A função de cache original
@st.cache_data
def load_csv_from_zip_cached(uploaded_file, selected_csv):
    """Função com cache para carregar dados."""
    with zipfile.ZipFile(uploaded_file, "r") as zip_ref:
        with zip_ref.open(selected_csv) as f:
            stringio = StringIO(f.read().decode('utf-8'))
            return pd.read_csv(stringio)

# Função sem cache
def load_csv_from_zip_no_cache(uploaded_file, selected_csv):
    """Função sem cache para carregar dados."""
    with zipfile.ZipFile(uploaded_file, "r") as zip_ref:
        with zip_ref.open(selected_csv) as f:
            stringio = StringIO(f.read().decode('utf-8'))
            return pd.read_csv(stringio)

# --- Título e Descrição Principal ---
st.title("🤖 Agente de Análise de Dados com Gemini")
st.write(
    "Faça o upload de um arquivo `.zip` para iniciar uma análise interativa com IA. "
    "Peça resumos, visualizações e insights sobre seus dados."
)

# --- Verificação da Chave de API com Guia de Correção ---
try:
    google_api_key = st.secrets["GOOGLE_API_KEY"]
except (KeyError, FileNotFoundError):
    st.error(
        """
        **Chave de API do Google não encontrada!**

        Para corrigir, siga estes passos:
        1. Crie uma pasta chamada `.streamlit` na raiz do seu projeto.
        2. Dentro dela, crie um arquivo chamado `secrets.toml`.
        3. Adicione sua chave ao arquivo da seguinte forma:
           ```toml
           GOOGLE_API_KEY = "SUA_CHAVE_DE_API_AQUI"
           ```
        **Após salvar o arquivo, por favor, reinicie o aplicativo do Streamlit.**
        """
    )
    st.stop()

# --- Lógica de Upload e Seleção de Arquivo ---
uploaded_file = st.file_uploader(
    "Faça upload de um arquivo .zip",
    type="zip"
)

# Inicializa o estado da sessão para o histórico e o dataframe
if 'history' not in st.session_state:
    st.session_state.history = []
if 'df' not in st.session_state:
    st.session_state.df = None
if 'user_question' not in st.session_state:
    st.session_state.user_question = ""

if uploaded_file:
    try:
        with zipfile.ZipFile(uploaded_file, "r") as zip_ref:
            csv_files = [f for f in zip_ref.namelist() if f.endswith('.csv')]
            if csv_files:
                selected_csv = st.selectbox("Selecione um arquivo CSV para analisar:", csv_files)
                
                # Decide qual função de carregamento usar com base no checkbox
                if use_cache:
                    st.session_state.df = load_csv_from_zip_cached(uploaded_file, selected_csv)
                else:
                    st.session_state.df = load_csv_from_zip_no_cache(uploaded_file, selected_csv)
    except Exception as e:
        st.error(f"Erro ao processar o arquivo ZIP: {e}")
        st.session_state.df = None

if st.session_state.df is not None:
    df = st.session_state.df
    st.success(f"Arquivo '{selected_csv}' carregado com sucesso.")
    
    # --- Seção de Análise Inicial (Controlada pelo Checkbox) ---
    if show_initial_analysis:
        with st.expander("Ver Análise Inicial e Amostra dos Dados", expanded=True):
            col1, col2 = st.columns(2)
            with col1:
                st.write("**Dimensões do Conjunto de Dados:**")
                st.write(f"{df.shape[0]} linhas e {df.shape[1]} colunas.")
            with col2:
                st.write("**Valores Nulos por Coluna:**")
                st.dataframe(df.isnull().sum().rename("Contagem de Nulos").to_frame(), height=200)
            st.write("**Amostra dos Dados:**")
            st.dataframe(df.head())

    st.subheader("Interaja com o Agente")
    
    # --- Botões de Ação Rápida ---
    col_btn1, col_btn2, col_btn3 = st.columns(3)
    
    if col_btn1.button("Descrever os dados (estatísticas)"):
        st.session_state.user_question = "Qual a variabilidade do dataset inteiro?"
    
    if col_btn2.button("Analisar correlações (heatmap)"):
        st.session_state.user_question = "Qual a correlação entre as variáveis?"

    if col_btn3.button("Contar valores na coluna 'Class'"):
        if 'Class' in df.columns:
            st.session_state.user_question = "Qual a frequência de valores na coluna 'Class'?"
        else:
            st.warning("A coluna 'Class' não foi encontrada neste arquivo.")

    user_question = st.text_input(
        "Ou faça uma pergunta livre:",
        placeholder="Gere um histograma da coluna 'Amount'",
        value=st.session_state.user_question
    )

    if user_question:
        with st.spinner("O Agente está analisando... 🧠"):
            try:
                # --- ATUALIZAÇÃO DO MODELO ---
                llm = ChatGoogleGenerativeAI(model="gemini-1.5-pro-latest", temperature=0, google_api_key=google_api_key)
                
                AGENT_PREFIX = """
                Você é o 'Agente Insight', um assistente de IA especialista em análise de dados.
                Seu objetivo é fornecer respostas claras, precisas e, quando solicitado, gerar visualizações de dados.
                Ao gerar gráficos, sempre use as bibliotecas matplotlib ou seaborn.
                Responda sempre em português do Brasil.
                """

                agent = create_pandas_dataframe_agent(
                    llm, 
                    df, 
                    prefix=AGENT_PREFIX, 
                    verbose=False, 
                    agent_type="openai-tools", 
                    handle_parsing_errors=True, 
                    allow_dangerous_code=True
                )
                
                plt.close('all')
                response = agent.invoke({"input": user_question})
                output_text = response.get("output", "Não foi possível gerar uma resposta.")

                st.success("✅ Resposta do Agente:")
                st.write(output_text)
                
                fig = plt.gcf()
                if len(fig.get_axes()) > 0:
                    st.write("---")
                    st.subheader("📊 Gráfico Gerado")
                    st.pyplot(fig)

                st.session_state.history.append({"question": user_question, "answer": output_text})
                st.session_state.user_question = "" # Limpa a caixa de texto após a execução

            except Exception as e:
                error_message = str(e)
                if "429" in error_message and "quota" in error_message:
                    st.error("**Erro de Limite de Uso (Quota):** Você excedeu o número de requisições permitidas. Por favor, aguarde um minuto e tente novamente, ou configure o faturamento no Google Cloud.")
                else:
                    st.error(f"**Ocorreu um erro durante a execução do agente:** {error_message}")
else:
    st.info("Aguardando o upload de um arquivo .zip para começar a análise exploratória.")

# --- Seção de Histórico (Controlada pelo Checkbox) ---
if show_history and st.session_state.history:
    st.write("---")
    st.subheader("Histórico da Análise")
    for i, exchange in enumerate(reversed(st.session_state.history)):
        with st.expander(f"Pergunta {len(st.session_state.history) - i}: {exchange['question']}"):
            st.write(exchange["answer"])
