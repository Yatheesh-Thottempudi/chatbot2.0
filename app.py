import streamlit as st
import os
import tempfile
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpoint, ChatHuggingFace
from langchain_community.vectorstores import FAISS
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.memory import ConversationBufferMemory
from langchain_core.messages import HumanMessage

# Load environment variables
load_dotenv()

# --- STEP 1: UI CONFIGURATION ---
st.set_page_config(
    page_title="InsightPDF | AI Chatbot",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Premium Design
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
    
    html, body, [data-testid="stAppViewContainer"] {
        font-family: 'Inter', sans-serif;
        background: radial-gradient(circle at top right, #1a1a2e, #16213e, #0f3460);
        color: #e94560;
    }
    
    .stHeader {
        background: transparent;
    }
    
    .main-title {
        font-size: 3.5rem;
        font-weight: 800;
        background: linear-gradient(90deg, #e94560, #0f3460);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
        text-align: center;
    }
    
    .sub-title {
        font-size: 1.2rem;
        color: #95a5a6;
        text-align: center;
        margin-bottom: 3rem;
    }

    [data-testid="stSidebar"] {
        background-color: rgba(255, 255, 255, 0.03) !important;
        backdrop-filter: blur(10px);
        border-right: 1px solid rgba(255, 255, 255, 0.1);
    }

    .stChatMessage {
        border-radius: 20px;
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        padding: 1rem;
        margin-bottom: 1rem;
        transition: transform 0.2s ease;
    }
    
    .stChatMessage:hover {
        transform: translateY(-2px);
        background: rgba(255, 255, 255, 0.08);
    }

    .stButton>button {
        background: linear-gradient(45deg, #e94560, #0f3460);
        color: white;
        border: none;
        padding: 0.6rem 2rem;
        border-radius: 12px;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .stButton>button:hover {
        box-shadow: 0 4px 15px rgba(233, 69, 96, 0.4);
        transform: scale(1.02);
    }

    .stTextInput>div>div>input {
        background: rgba(255, 255, 255, 0.05);
        color: white;
        border: 1px solid rgba(255, 255, 255, 0.2);
        border-radius: 12px;
    }

    /* Integrated Upload Bar */
    .stFileUploader {
        width: auto !important;
        padding: 0 !important;
    }
    
    .stFileUploader > section {
        min-height: unset !important;
        padding: 0 !important;
        border: none !important;
        background: transparent !important;
    }

    /* Hide the 'Drag and drop' text for compact view */
    .stFileUploader section div div {
        display: none !important;
    }
    
    /* Style the upload icon button */
    .stFileUploader label {
        display: flex;
        align-items: center;
        justify-content: center;
        background: rgba(233, 69, 96, 0.2);
        border-radius: 50%;
        width: 45px;
        height: 45px;
        cursor: pointer;
        font-size: 20px;
        transition: all 0.3s ease;
        margin: 0 !important;
    }
    
    .stFileUploader label:hover {
        background: rgba(233, 69, 96, 0.4);
        transform: rotate(15deg);
    }
</style>
""", unsafe_allow_html=True)

# --- STEP 2: APP LOGIC ---

# Constants
HF_TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN")
MODEL_REPO_ID = "Qwen/Qwen2.5-7B-Instruct"

@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

def get_llm():
    """Returns a ChatHuggingFace model using Qwen-2.5-7B for trending native serverless support."""
    try:
        endpoint = HuggingFaceEndpoint(
            repo_id=MODEL_REPO_ID,
            max_new_tokens=1024,
            temperature=0.7,
            huggingfacehub_api_token=HF_TOKEN,
            timeout=300
        )
        return ChatHuggingFace(llm=endpoint)
    except Exception as e:
        if "403" in str(e):
            st.error("🔑 **Authentication Error (403)**: Your token lacks permissions for 'Inference Providers'.")
            st.info("💡 **Fix**: Go to [HF Token Settings](https://huggingface.co/settings/tokens) and enable 'Make calls to Inference Providers'.")
        else:
            st.error(f"❌ **LLM Error**: {str(e)}")
        return None

def process_document(input_data, input_type="PDF"):
    docs = []
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    
    if input_type == "PDF":
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(input_data.getvalue())
            tmp_path = tmp.name
        try:
            loader = PyPDFLoader(tmp_path)
            documents = loader.load()
            docs = text_splitter.split_documents(documents)
            return docs, documents
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
    else:
        from langchain_core.documents import Document
        documents = [Document(page_content=input_data)]
        docs = text_splitter.split_documents(documents)
        return docs, documents

def create_vectorstore(docs):
    embeddings = get_embeddings()
    return FAISS.from_documents(docs, embeddings)

def get_summary(documents):
    if not documents:
        return "No content found to summarize."
    full_text = " ".join([doc.page_content for doc in documents[:5]]) 
    
    llm = get_llm()
    if not llm:
        return "Summary generation failed due to model initialization error."
        
    prompt = f"Summarize the following text in absolute detail. Focus on the main purpose and key points: \n\n {full_text[:3000]}"
    try:
        response = llm.invoke([HumanMessage(content=prompt)])
        return response.content
    except Exception as e:
        return f"Error: {str(e)}"

# --- STEP 3: INTERFACE ---

st.markdown('<h1 class="main-title">InsightPDF</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-title">Intelligent Chat & Summarization for Your Knowledge Base</p>', unsafe_allow_html=True)

with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/337/337946.png", width=80)
    st.markdown("## 📊 Status")
    
    if "current_source" in st.session_state:
        st.success(f"📍 Active PDF: {st.session_state.current_source}")
        
        # Summarization feature
        if st.button("📝 Summarize PDF Content"):
            with st.spinner("⏳ Synthesizing summary..."):
                st.session_state.summary = get_summary(st.session_state.documents)
        
        if st.session_state.get("summary"):
            st.markdown("### 📋 PDF Summary")
            st.info(st.session_state.summary)

        if st.button("🗑️ Clear Knowledge"):
            for key in ["vectorstore", "documents", "current_source", "summary", "messages"]:
                if key in st.session_state:
                    del st.session_state[key]
            st.rerun()
    else:
        st.info("💡 General Chat Mode active. Upload a PDF for document-specific insights.")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Integrated Upload & Chat Container
chat_cols = st.columns([1, 8])

with chat_cols[0]:
    # Compact PDF Uploader icon
    uploaded_file = st.file_uploader("📎", type="pdf", label_visibility="collapsed", key="integrated_uploader")
    if uploaded_file and ("vectorstore" not in st.session_state or st.session_state.get("current_source") != uploaded_file.name):
        with st.spinner(""):
            docs, raw_docs = process_document(uploaded_file, "PDF")
            st.session_state.vectorstore = create_vectorstore(docs)
            st.session_state.documents = raw_docs
            st.session_state.current_source = uploaded_file.name
            st.session_state.summary = None
        st.toast(f"✅ Document Ready: {uploaded_file.name}")
        st.rerun()

with chat_cols[1]:
    if user_input := st.chat_input("Ask about your PDF or anything else..."):
        # Store user message
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            chat_model = get_llm()
            if not chat_model:
                st.warning("⚠️ Chat unavailable. Please check your token permissions.")
            else:
                with st.spinner("🧠 Thinking..."):
                    try:
                        # Check if we should use RAG or General Chat
                        if "vectorstore" in st.session_state:
                            # --- RAG Mode (PDF context) ---
                            system_instruction = "Use the following pieces of context to answer the question at the end. If you don't know the answer, just say that you don't know. Keep the answer concise and professional."
                            retriever = st.session_state.vectorstore.as_retriever(search_kwargs={"k": 3})
                            
                            prompt = ChatPromptTemplate.from_messages([
                                ("system", system_instruction + "\n\nCONTEXT:\n{context}"),
                                ("human", "{input}"),
                            ])
                            
                            combine_docs_chain = create_stuff_documents_chain(chat_model, prompt)
                            rag_chain = create_retrieval_chain(retriever, combine_docs_chain)
                            response = rag_chain.invoke({"input": user_input})
                            answer = response["answer"]
                        else:
                            # --- General Chat Mode (No PDF) ---
                            response = chat_model.invoke([HumanMessage(content=user_input)])
                            answer = response.content
                        
                        st.markdown(answer)
                        st.session_state.messages.append({"role": "assistant", "content": answer})
                    except Exception as e:
                        if "403" in str(e):
                            st.error("🔑 **403 Forbidden**: Your token continues to be blocked by an Inference Provider. Please update your token permissions.")
                            st.info("💡 **Fix**: [Update Token Permissions](https://huggingface.co/settings/tokens)")
                        else:
                            st.error(f"❌ Error: {str(e)}")
