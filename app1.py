import os
import streamlit as st
from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import ConversationalRetrievalChain
from langchain_groq import ChatGroq
import pandas as pd

# ----------------------------
# Load environment variables
# ----------------------------
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    st.error("❌ No GROQ_API_KEY found. Please set it in your .env file.")
    st.stop()

# ----------------------------
# Streamlit Config
# ----------------------------
st.set_page_config(page_title="Get your answer from PDF Chatbot", layout="wide")

# ----------------------------
# Session State
# ----------------------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "uploaded_files" not in st.session_state:
    st.session_state.uploaded_files = []

if "pdf_stats" not in st.session_state:
    st.session_state.pdf_stats = {}  # Store per-file stats

if "question_count" not in st.session_state:
    st.session_state.question_count = {}  # Track number of questions asked per PDF

# ----------------------------
# Embedding Model
# ----------------------------
embedding_model_name = "sentence-transformers/all-MiniLM-L6-v2"
embedding_model = HuggingFaceEmbeddings(model_name=embedding_model_name)

# ----------------------------
# Sidebar - File Upload
# ----------------------------
st.sidebar.header("📂 Upload PDF")
uploaded_file = st.sidebar.file_uploader("Upload a PDF", type="pdf")

if uploaded_file:
    file_name = uploaded_file.name
    if file_name not in st.session_state.uploaded_files:
        st.session_state.uploaded_files.append(file_name)

        with open(file_name, "wb") as f:
            f.write(uploaded_file.getbuffer())

        # Load & split PDF
        loader = PyPDFLoader(file_name)
        documents = loader.load()

        chunk_size = 1000
        chunk_overlap = 200
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        chunks = text_splitter.split_documents(documents)

        # Store PDF stats
        st.session_state.pdf_stats[file_name] = {
            "chunks": len(chunks),
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "embedding_model": embedding_model_name,
            "total_tokens_est": len(" ".join([c.page_content for c in chunks]).split())
        }

        st.session_state.question_count[file_name] = 0  # Initialize question counter

        # Create vector DB & persist
        vectordb = Chroma.from_documents(chunks, embedding=embedding_model, persist_directory="chroma_db")
        vectordb.persist()
        st.sidebar.success(f"✅ {file_name} processed & added to DB")

# ----------------------------
# Sidebar - Uploaded PDFs
# ----------------------------
st.sidebar.markdown("### Uploaded PDFs")
for f in st.session_state.uploaded_files:
    st.sidebar.write(f"📄 {f}")

# ----------------------------
# Sidebar - Analytics Chart
# ----------------------------
if st.session_state.question_count:
    st.sidebar.markdown("### 📊 Questions Asked per PDF")
    df_counts = pd.DataFrame.from_dict(st.session_state.question_count, orient='index', columns=['Questions'])
    st.sidebar.bar_chart(df_counts)

# ----------------------------
# Load Vector DB
# ----------------------------
if os.path.exists("chroma_db"):
    vectordb = Chroma(persist_directory="chroma_db", embedding_function=embedding_model)
    retriever = vectordb.as_retriever(search_kwargs={"k": 3})
else:
    retriever = None

# ----------------------------
# Main Layout
# ----------------------------
col1, col2 = st.columns([2, 1])

with col1:
    st.image(r"C:\Users\sriva\OneDrive\Desktop\chatbotstreamlit\venv\Cool-Chatbot-Statistics-2024-scaled (1).jpg", width=250)
    st.title("💬 Document Q/A Chatbot")

    user_query = st.text_input("Ask something about your PDFs:")

    if user_query:
        if retriever:
            llm = ChatGroq(model="gemma2-9b-it", groq_api_key=GROQ_API_KEY, temperature=0)

            st.markdown("### 🤖 Answering your question...")

            qa_chain = ConversationalRetrievalChain.from_llm(
                llm, retriever=retriever, return_source_documents=True
            )

            result = qa_chain({"question": user_query, "chat_history": st.session_state.chat_history})

            st.session_state.chat_history.append((user_query, result["answer"]))

            # Increment question counter for the most recent uploaded PDF
            if st.session_state.uploaded_files:
                last_pdf = st.session_state.uploaded_files[-1]
                st.session_state.question_count[last_pdf] += 1

            st.markdown(f"**Answer:** {result['answer']}")

            st.markdown("**Sources:**")
            for doc in result["source_documents"]:
                st.markdown(f"- {doc.metadata.get('source', 'Unknown')}")
        else:
            st.warning("⚠️ Please upload a PDF to start asking questions.")

    # Toggleable Chat History
    if st.button("📜 Show/Hide Chat History"):
        st.session_state.show_history = not st.session_state.get("show_history", False)

    if st.session_state.get("show_history", False):
        if st.session_state.chat_history:
            st.markdown("### 💬 Chat History")
            for q, a in st.session_state.chat_history:
                st.write(f"**You:** {q}")
                st.write(f"**Bot:** {a}")

with col2:
    st.markdown("### 📄 PDF Processing Stats")
    if st.session_state.pdf_stats:
        for fname, stats in st.session_state.pdf_stats.items():
            with st.expander(f"📊 Stats for {fname}"):
                st.write(f"- **Chunks:** {stats['chunks']}")
                st.write(f"- **Chunk Size:** {stats['chunk_size']} chars")
                st.write(f"- **Overlap:** {stats['chunk_overlap']} chars")
                st.write(f"- **Embedding Model:** `{stats['embedding_model']}`")
                st.write(f"- **Estimated Tokens:** {stats['total_tokens_est']}")
