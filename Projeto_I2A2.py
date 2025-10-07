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
    st.header("Configurações")
    use_cache = st.checkbox("Performance (Cache)", value=True)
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
    if not user_question.strip():
        st.warning("Por favor, digite uma pergunta.")
        return

    with st.spinner("O Agente está analisando... 🧠"):
        try:
            llm = ChatGoogleGenerativeAI(model="gemini-1.5-pro-latest", temperature=0, google_api_key=api_key)
            
            AGENT_PREFIX = """
            Você é um assistente de IA especialista em análise de dados.
            Seu objetivo é fornecer respostas claras e, quando solicitado, gerar visualizações de dados.
            Ao gerar gráficos, use matplotlib ou seaborn. Responda em português do Brasil.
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

        except Exception as e:
            st.error(f"**Ocorreu um erro durante a execução do agente:** {str(e)}")


# --- Interface Principal ---
st.title("🤖 Agente de Análise de Dados com Gemini")
st.write("Faça o upload de um arquivo `.zip` contendo seu CSV para iniciar a análise.")

try:
    google_api_key = st.secrets["GOOGLE_API_KEY"]
except (KeyError, FileNotFoundError):
    st.error("Chave de API do Google não encontrada no Streamlit Secrets. Por favor, configure o arquivo `secrets.toml`.")
    st.stop()

uploaded_file = st.file_uploader("Faça upload de um arquivo .zip", type="zip", label_visibility="collapsed")

if 'history' not in st.session_state:
    st.session_state.history = []
if 'df' not in st.session_state:
    st.session_state.df = None

if uploaded_file:
    try:
        with zipfile.ZipFile(uploaded_file, "r") as zip_ref:
            csv_files = [f for f in zip_ref.namelist() if f.endswith('.csv')]
            if csv_files:
                selected_csv = st.selectbox("Selecione o arquivo CSV dentro do .zip:", csv_files)
                load_func = load_csv_from_zip_cached if use_cache else load_csv_from_zip_no_cache
                st.session_state.df = load_func(uploaded_file, selected_csv)
    except Exception as e:
        st.error(f"Erro ao processar o arquivo ZIP: {e}")
        st.session_state.df = None

if st.session_state.df is not None:
    df = st.session_state.df
    st.success(f"Arquivo '{selected_csv}' carregado com sucesso. Abaixo está uma amostra dos seus dados.")
    
    # --- EXIBE A TABELA NORMAL ---
    st.dataframe(df)
    st.divider()

    # --- CAMPO ÚNICO PARA PERGUNTAS ---
    st.subheader("Faça uma pergunta sobre seus dados")
    with st.form("free_text_form", clear_on_submit=True):
        user_question = st.text_input("Sua pergunta:", placeholder="Ex: 'Qual a média da coluna X?' ou 'Gere um gráfico de barras da coluna Y'", label_visibility="collapsed")
        submitted = st.form_submit_button("Enviar Pergunta ao Agente")
        if submitted:
            run_agent(df, google_api_key, user_question)
else:
    st.info("Aguardando o upload de um arquivo .zip para começar.")

# --- SEÇÃO DE HISTÓRICO ---
if show_history and st.session_state.history:
    st.divider()
    st.subheader("Histórico da Análise")
    for i, exchange in enumerate(reversed(st.session_state.history)):
        with st.expander(f"Pergunta {len(st.session_state.history) - i}: {exchange['question']}"):
            st.write(exchange["answer"])
