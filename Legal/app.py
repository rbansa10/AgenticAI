
# execute C:\AIScript\Legal\.venv\Scripts\python.exe -m streamlit run app.py
import streamlit as st
import os
from pathlib import Path
from dotenv import load_dotenv
import uuid
from utils import load_all_pdfs, create_vectorstore
from chains import build_rag_chain

# Load API key from workspace .env
load_dotenv(Path(__file__).parent.parent / ".env")
GOOGLE_API_KEY = os.getenv('GOOGLE_API_KEY')

st.set_page_config(page_title="Legal RAG", layout="wide")
st.title("⚖️ Legal Document RAG Assistant")

if not GOOGLE_API_KEY:
    st.error("❌ GOOGLE_API_KEY missing from .env file")
    st.stop()

# Configurable paths
PROJECT_ROOT = Path(__file__).parent
CASE_ROOT = PROJECT_ROOT / "Case_pdfs"
SAMPLE_ROOT = PROJECT_ROOT / "Sample_Docs"
CASE_ROOT.mkdir(parents=True, exist_ok=True)
SAMPLE_ROOT.mkdir(parents=True, exist_ok=True)

st.sidebar.success("✅ API Ready")

# Session state
if 'vectorstore' not in st.session_state:
    st.session_state.vectorstore = None
if 'case_vectorstore' not in st.session_state:
    st.session_state.case_vectorstore = None
if 'case_docs' not in st.session_state:
    st.session_state.case_docs = []
if 'last_question' not in st.session_state:
    st.session_state.last_question = ""
if 'last_response' not in st.session_state:
    st.session_state.last_response = ""

tab1, tab2, tab3 = st.tabs(["📁 Cases", "📚 Reference", "💬 Query"])

with tab1:
    st.header("Case Document Manager")
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("➕ New Case")
        case_name = st.text_input("Case Name")
        if st.button("Create New Case", type="primary") and case_name:
            case_id = str(uuid.uuid4())[:8]
            case_folder = CASE_ROOT / f"{case_id}_{case_name}"
            case_folder.mkdir(exist_ok=True)
            st.success(f"✅ Created: `{case_folder}`")
            st.info("💡 Add PDFs to this folder and click 'Index Case'")
    
    with col2:
        st.subheader("📂 Existing Cases")
        cases = [f for f in CASE_ROOT.iterdir() if f.is_dir()]
        selected_case = st.selectbox("Select case", [""] + [f.name for f in cases])
        if selected_case:
            st.session_state.selected_case_name = selected_case
        
        if selected_case:
            case_path = CASE_ROOT / selected_case
            if st.button("📂 Open Folder"):
                os.startfile(str(case_path))
            
            uploaded = st.file_uploader("📤 Upload PDF", type="pdf", key="case_upload")
            if uploaded:
                with open(case_path / uploaded.name, "wb") as f:
                    f.write(uploaded.getvalue())
                st.success(f"✅ Saved: {uploaded.name}")
                if st.button("🔄 Index Case"):
                    with st.spinner("Indexing case documents..."):
                        st.session_state.case_docs = load_all_pdfs(case_path)
                        st.session_state.case_vectorstore = create_vectorstore(st.session_state.case_docs)
                        st.success("✅ Case indexed!")
    
    # Index selected case
    if selected_case and st.button("🔄 Index Selected Case"):
        case_path = CASE_ROOT / selected_case
        with st.spinner("Indexing..."):
            st.session_state.case_docs = load_all_pdfs(case_path)
            st.session_state.case_vectorstore = create_vectorstore(st.session_state.case_docs)
            st.success("✅ Case indexed!")

with tab2:
    st.header("Reference Documents")
    if st.button("🔄 Load Sample Docs", type="primary"):
        with st.spinner("Indexing reference documents..."):
            docs = load_all_pdfs(SAMPLE_ROOT)
            st.session_state.vectorstore = create_vectorstore(docs)
            st.success("✅ Reference docs indexed!")
    
    if st.session_state.vectorstore:
        st.success("✅ Reference vectorstore ready")

with tab3:
    st.header("💬 Ask Legal Questions")
    
    # Select vectorstores
    col1, col2 = st.columns(2)
    with col1:
        use_ref = st.checkbox("Use Reference Docs", value=True)
    with col2:
        use_case = st.checkbox("Use Case Docs", value=True)
    
    if st.button("🔗 Build RAG Chain", type="secondary"):
        vectorstore = st.session_state.vectorstore if use_ref else None
        case_docs = st.session_state.case_docs if use_case else []
        st.session_state.chain = build_rag_chain(vectorstore, case_docs, GOOGLE_API_KEY)
        st.success("✅ RAG Chain ready!")
    
    question = st.text_area("Your legal question:", height=100)
    if st.button("🚀 Analyze", type="primary") and 'chain' in st.session_state:
        with st.spinner("Analyzing..."):
            response = st.session_state.chain.invoke({"question": question})
            st.session_state.last_question = question
            st.session_state.last_response = response

    if st.session_state.last_response:
        st.markdown("### 📋 Legal Analysis")
        st.write(st.session_state.last_response)

        # Build downloadable report
        from datetime import datetime
        case_name = st.session_state.get("selected_case_name", "case")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_lines = [
            "LEGAL ANALYSIS REPORT",
            "=" * 60,
            f"Generated : {datetime.now().strftime('%d %B %Y, %H:%M')}",
            f"Case      : {case_name}",
            "=" * 60,
            "",
            "QUESTION",
            "-" * 40,
            st.session_state.last_question,
            "",
            "ANALYSIS",
            "-" * 40,
            st.session_state.last_response,
            "",
            "=" * 60,
            "Generated by Legal RAG Assistant (Gemini)",
        ]
        report_text = "\n".join(report_lines)

        st.download_button(
            label="⬇️ Download Summary (TXT)",
            data=report_text.encode("utf-8"),
            file_name=f"legal_summary_{timestamp}.txt",
            mime="text/plain",
        )