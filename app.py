import streamlit as st
import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_mistralai import MistralAIEmbeddings, ChatMistralAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

load_dotenv()
mistral_api_key = os.getenv("MISTRAL_API_KEY")

st.set_page_config(
    page_title="Ayush Towers Support Assistant",
    page_icon="📡",
    layout="wide"
)

st.markdown("""
<style>
    .main { background-color: #0e1117; }
    .stChatFloatingInputContainer { bottom: 20px; }
    .stChatMessage { border-radius: 12px; padding: 12px; margin-bottom: 10px; }
    div[data-testid="stSidebar"] { background-color: #161b22; border-right: 1px solid #30363d; }
</style>
""", unsafe_allow_html=True)

if not mistral_api_key:
    st.error("MISTRAL_API_KEY missing from .env file! Please add it to continue.")
    st.stop()

@st.cache_resource(show_spinner="Initializing Ayush Towers Knowledge Base...")
def initialize_vector_store():
    pdf_path = "data/Ayush_Towers_RAG_Master_v5.pdf"
    
    if not os.path.exists(pdf_path):
        st.error(f"Knowledge base not found at {pdf_path}. Please ensure the file is in the correct directory.")
        st.stop()
        
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()
    
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    splits = text_splitter.split_documents(docs)
    
    embeddings = MistralAIEmbeddings(api_key=mistral_api_key)
    vectorstore = FAISS.from_documents(splits, embeddings)
    
    return vectorstore.as_retriever(search_kwargs={"k": 3})

retriever = initialize_vector_store()

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.title("📡 Ayush Towers RAG")
    st.caption("AI-Powered Support Desk Engine")
    st.success("✅ Knowledge Base Loaded Automatically")
    st.divider()
    
    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

st.header("Telecom Support Intelligence Desk")
st.caption("Ask questions regarding recharge plans, SIM services, fiber troubleshooting, and billing rules.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

user_query = st.chat_input("Enter your telecom support question...")

if user_query:
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    llm = ChatMistralAI(model="mistral-small-latest", api_key=mistral_api_key, temperature=0.2)
    
    prompt = ChatPromptTemplate.from_template("""
    You are the official Tier-1 support assistant for Ayush Towers Telecom.
    Answer the customer's question clearly, politely, and accurately using ONLY the provided context below.
    If the context does not contain the answer, state that you do not have that specific information and direct them to call 198.

    Context:
    {context}

    Customer Query:
    {question}

    Support Response:
    """)

    rag_chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    with st.chat_message("assistant"):
        response_container = st.empty()
        full_response = ""
        for chunk in rag_chain.stream(user_query):
            full_response += chunk
            response_container.markdown(full_response + "▌")
        response_container.markdown(full_response)
    
    st.session_state.messages.append({"role": "assistant", "content": full_response})