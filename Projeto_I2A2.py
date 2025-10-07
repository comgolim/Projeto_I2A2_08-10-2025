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

# --- Otimização de Performance com Caching ---
@st.cache_data
def load_csv_from_zip(zip_file, selected_csv):
    with zipfile.ZipFile(zip_file, "r") as zip_ref:
        with zip_ref.open(selected_csv) as f:
            stringio = StringIO(f.read().decode('utf-8'))
            return pd.read_csv(stringio)

st.title("🤖 Agente de Análise de Dados com Gemini")
st.write(
    "Faça o upload de um arquivo `.zip` para iniciar uma análise interativa com IA. "
    "Peça resumos, visualizações e insights sobre seus dados."
)

# --- Configuração da Chave de API (Método Seguro) ---
try:
    google_api_key = st.secrets["GOOGLE_API_KEY"]
except (KeyError, FileNotFoundError):
    st.error("Chave de API do Google não encontrada. Por favor, configure-a no arquivo .streamlit/secrets.toml.")
    st.stop()

# --- Lógica de Upload e Seleção de Arquivo ---
uploaded_file = st.file_uploader(
    "Faça o upload de um arquivo .zip",
    type="zip"
)

# Inicializa o estado da sessão para o histórico
if 'history' not in st.session_state:
    st.session_state.history = []

if uploaded_file:
    try:
        with zipfile.ZipFile(uploaded_file, "r") as zip_ref:
            csv_files = [f for f in zip_ref.namelist() if f.endswith('.csv')]
            if csv_files:
                selected_csv = st.selectbox("Selecione um arquivo CSV para analisar:", csv_files)
                df = load_csv_from_zip(uploaded_file, selected_csv)

                st.success(f"Arquivo '{selected_csv}' carregado com sucesso.")
                st.subheader("Análise Inicial Rápida")

                col1, col2 = st.columns(2)
                
                with col1:
                    st.write("**Dimensões do Conjunto de Dados:**")
                    st.write(f"{df.shape[0]} linhas e {df.shape[1]} colunas.")
                
                with col2:
                    st.write("**Valores Nulos por Coluna:**")
                    st.dataframe(df.isnull().sum().rename("Contagem de Nulos").to_frame(), height=200)

                st.subheader("Explore os Dados")
                st.dataframe(df.head())

                user_question = st.text_input(
                    "Faça uma pergunta sobre os dados:",
                    placeholder="Qual a correlação entre as variáveis?"
                )

                if user_question:
                    with st.spinner("O Agente está analisando... "):
                        try:
                            llm = ChatGoogleGenerativeAI(
                                model="gemini-2.5-pro", 
                                temperature=0,
                                google_api_key=google_api_key
                            )
                            
                            AGENT_PREFIX = """
                            Você é o 'Agente Insight', um assistente de IA especialista em análise de dados. Sua principal função é fornecer insights claros e, sempre que possível, visuais.

                            **SUAS REGLAS DE COMPORTAMENTO:**
                            1. **Análise de Frequência:** Se perguntado sobre "valores frequentes", identifique colunas adequadas (categóricas ou com <25 valores únicos) e mostre o `.value_counts()` para cada uma. Não peça esclarecimentos.
                            2. **Análise de Variabilidade/Distribuição:** Se perguntado sobre a distribuição de uma coluna, sua resposta principal DEVE ser um histograma e um boxplot. Se a pergunta for sobre o dataset inteiro, use `df.describe()`.
                            3. **Análise de Correlação:** Se perguntado sobre "correlação", sua resposta principal DEVE ser um heatmap.
                            4. **Priorize o Visual:** Sempre prefira uma resposta gráfica quando ela puder ilustrar melhor o ponto. O objetivo é ser uma ferramenta de EDA visualmente rica.
                            """

                            agent = create_pandas_dataframe_agent(
                                llm, df, prefix=AGENT_PREFIX, verbose=False, agent_type="openai-tools",
                                handle_parsing_errors=True, allow_dangerous_code=True,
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
                            st.error(f"Ocorreu um erro durante a execução do agente: {e}")
            else:
                st.warning("O arquivo .zip não contém nenhum arquivo CSV.")
else:
    st.info("Aguardando o upload de um arquivo .zip para começar a análise exploratória.")

if st.session_state.history:
    st.write("---")
    st.subheader("Histórico da Análise")
    for i, exchange in enumerate(reversed(st.session_state.history)):
        with st.expander(f"Pergunta {len(st.session_state.history) - i}: {exchange['question']}"):
            st.write(exchange["answer"])