import streamlit as st
import pandas as pd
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
    use_cache = st.checkbox("Performance (Cache)", value=True)
    show_initial_analysis = st.checkbox("Análise Inicial", value=True)
    show_history = st.checkbox("Histórico", value=True)

# --- Funções de Carregamento de Dados ---
@st.cache_data
def load_csv_from_zip_cached(uploaded_file, selected_csv):
    with zipfile.ZipFile(uploaded_file, "r") as zip_ref:
        with zip_ref.open(selected_csv) as f:
            return pd.read_csv(StringIO(f.read().decode('utf-8')))

def load_csv_from_zip_no_cache(uploaded_file, selected_csv):
    with zipfile.ZipFile(uploaded_file, "r") as zip_ref:
        with zip_ref.open(selected_csv) as f:
            return pd.read_csv(StringIO(f.read().decode('utf-8')))

# --- Função Centralizada para Executar o Agente ---
def run_agent(df, api_key, user_question):
    """Invoca o agente de análise de dados e exibe a resposta."""
    with st.spinner("O Agente está analisando... 🧠"):
        try:
            llm = ChatGoogleGenerativeAI(model="gemini-1.5-pro-latest", temperature=0, google_api_key=api_key)
            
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
            
            plt.close('all') # Garante que gráficos anteriores sejam limpos
            response = agent.invoke({"input": user_question})
            output_text = response.get("output", "Não foi possível gerar uma resposta.")

            st.success("✅ Resposta do Agente:")
            st.write(output_text)
            
            # Tenta exibir qualquer gráfico que o agente tenha gerado
            fig = plt.gcf()
            if len(fig.get_axes()) > 0:
                st.write("---")
                st.subheader("📊 Gráfico Gerado")
                st.pyplot(fig)

            # Adiciona ao histórico da sessão
            st.session_state.history.append({"question": user_question, "answer": output_text})

        except Exception as e:
            error_message = str(e)
            if "429" in error_message and "quota" in error_message:
                st.error("**Erro de Limite de Uso (Quota):** Você excedeu o número de requisições permitidas. Por favor, aguarde e tente novamente.")
            else:
                st.error(f"**Ocorreu um erro durante a execução do agente:** {error_message}")


# --- Interface Principal ---
st.title("🤖 Agente de Análise de Dados com Gemini")
st.write("Faça o upload de um arquivo `.zip` para iniciar uma análise interativa com IA.")

try:
    google_api_key = st.secrets["GOOGLE_API_KEY"]
except (KeyError, FileNotFoundError):
    st.error("Chave de API do Google não encontrada no Streamlit Secrets. Por favor, configure `secrets.toml`.")
    st.stop()

uploaded_file = st.file_uploader("Faça upload de um arquivo .zip", type="zip")

if 'history' not in st.session_state:
    st.session_state.history = []
if 'df' not in st.session_state:
    st.session_state.df = None

if uploaded_file:
    try:
        with zipfile.ZipFile(uploaded_file, "r") as zip_ref:
            csv_files = [f for f in zip_ref.namelist() if f.endswith('.csv')]
            if csv_files:
                selected_csv = st.selectbox("Selecione um arquivo CSV para analisar:", csv_files)
                load_func = load_csv_from_zip_cached if use_cache else load_csv_from_zip_no_cache
                st.session_state.df = load_func(uploaded_file, selected_csv)
    except Exception as e:
        st.error(f"Erro ao processar o arquivo ZIP: {e}")
        st.session_state.df = None

if st.session_state.df is not None:
    df = st.session_state.df
    st.success(f"Arquivo '{selected_csv}' carregado com sucesso.")
    
    if show_initial_analysis:
        with st.expander("Ver Análise Inicial e Amostra dos Dados", expanded=True):
            # ... (código da análise inicial mantido igual) ...
            col1, col2 = st.columns(2)
            with col1:
                st.write("**Dimensões:**", f"{df.shape[0]} linhas e {df.shape[1]} colunas.")
            with col2:
                st.write("**Valores Nulos por Coluna:**")
                st.dataframe(df.isnull().sum().rename("Nulos").to_frame())
            st.write("**Amostra dos Dados:**")
            st.dataframe(df.head())

    st.subheader("Interaja com o Agente")
    
    # --- BOTÕES DE AÇÃO RÁPIDA QUE INVOCAM O AGENTE DIRETAMENTE ---
    col_btn1, col_btn2, col_btn3 = st.columns(3)
    
    if col_btn1.button("Descrever os dados (estatísticas)"):
        run_agent(df, google_api_key, "Execute uma análise estatística descritiva completa do dataframe.")
    
    if col_btn2.button("Analisar correlações (heatmap)"):
        run_agent(df, google_api_key, "Gere um heatmap de correlação para todas as variáveis numéricas do dataframe.")

    if col_btn3.button("Contar valores na coluna 'Class'"):
        if 'Class' in df.columns:
            run_agent(df, google_api_key, "Qual a frequência de cada valor na coluna 'Class'? Mostre a contagem e a porcentagem.")
        else:
            st.warning("A coluna 'Class' não foi encontrada neste arquivo para executar a contagem.")

    # --- CAMPO DE PERGUNTA LIVRE ---
    with st.form("free_text_form", clear_on_submit=True):
        user_question = st.text_input("Ou faça uma pergunta livre:", placeholder="Gere um histograma da coluna 'Amount'")
        submitted = st.form_submit_button("Enviar Pergunta ao Agente")
        if submitted and user_question:
            run_agent(df, google_api_key, user_question)
else:
    st.info("Aguardando o upload de um arquivo .zip para começar a análise.")

if show_history and st.session_state.history:
    st.write("---")
    st.subheader("Histórico da Análise")
    for i, exchange in enumerate(reversed(st.session_state.history)):
        with st.expander(f"Pergunta {len(st.session_state.history) - i}: {exchange['question']}"):
            st.write(exchange["answer"])
