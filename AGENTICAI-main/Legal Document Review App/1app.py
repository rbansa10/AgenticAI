# advanced_legal_app.py - New Streamlit app for case + reference docs
import os
import streamlit as st
from pathlib import Path
from datetime import datetime
import uuid
import shutil
from utils import extract_text_from_pdf, chunk_text, create_vector_store  # Reuse existing
from chains import build_rag_chain, build_summary_chain  # Reuse existing

# Paths
CASE_ROOT = Path("C:/AIScript/Legal/Case_pdfs")
SAMPLE_ROOT = Path("C:/AIScript/Legal/Sample_Docs")
CASE_ROOT.mkdir(parents=True, exist_ok=True)
SAMPLE_ROOT.mkdir(parents=True, exist_ok=True)

# Load API key
from dotenv import load_dotenv
load_dotenv("C:/AIScript/.env", override=True)
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

st.set_page_config(page_title="Advanced Legal Review", layout="wide")

st.title("⚖️ Advanced Legal Case Review with References")

# Sidebar
st.sidebar.header("Configuration")
api_key = st.sidebar.text_input("Gemini API Key", type="password", value=GOOGLE_API_KEY or "")
case_id = st.sidebar.text_input("Case ID (optional)")

tab1, tab2 = st.tabs(["📁 Case Management", "🔍 Query & Summary"])

with tab1:
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Upload Case Document")
        uploaded_pdf = st.file_uploader("Choose case PDF", type="pdf")
        
        if uploaded_pdf and api_key:
            if st.button("Save to Case Folder"):
                # Generate unique folder
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                folder_name = f"{case_id or 'case'}_{timestamp}_{str(uuid.uuid4())[:8]}"
                folder_path = CASE_ROOT / folder_name
                folder_path.mkdir()
                
                # Save PDF
                pdf_path = folder_path / uploaded_pdf.name
                with open(pdf_path, "wb") as f:
                    shutil.copyfileobj(uploaded_pdf, f)
                
                st.success(f"Saved to {folder_path}")
                st.session_state.current_case_folder = folder_path
    
    with col2:
        st.subheader("Select Existing Case")
        case_folders = [p for p in CASE_ROOT.iterdir() if p.is_dir()]
        selected_folder = st.selectbox("Case Folders", [f.name for f in case_folders])
        if selected_folder:
            st.session_state.current_case_folder = CASE_ROOT / selected_folder

with tab2:
    if "current_case_folder" in st.session_state and api_key:
        folder = st.session_state.current_case_folder
        
        # Process case PDFs
        case_pdfs = list(folder.glob("*.pdf"))
        if case_pdfs:
            st.info(f"Found {len(case_pdfs)} case document(s) in {folder.name}")
            
            # Extract & vectorize case
            case_text = ""
            for pdf in case_pdfs:
                text = extract_text_from_pdf(open(pdf, 'rb'))
                if text:
                    case_text += text
            
            case_chunks = chunk_text(case_text)
            @st.cache_resource
            def get_case_vectorstore():
                return create_vector_store(case_chunks, api_key)
            case_vectorstore = get_case_vectorstore()
            
            # Static sample docs vectorstore (cached)
            @st.cache_resource
            def get_sample_vectorstore():
                sample_texts = []
                for pdf in SAMPLE_ROOT.glob("*.pdf"):
                    text = extract_text_from_pdf(open(pdf, 'rb'))
                    if text:
                        sample_texts.append(text)
                sample_chunks = chunk_text("\n\n".join(sample_texts))
                return create_vector_store(sample_chunks, api_key)
            sample_vectorstore = get_sample_vectorstore()
            
            # Summary
            if st.button("📝 Generate Case Summary"):
                summary_chain = build_summary_chain(case_vectorstore, api_key)
                summary = summary_chain.invoke("Provide detailed case summary")
                st.markdown("### Case Summary")
                st.write(summary.content)
            
            # Query with dual context
            st.subheader("💬 Query Case + References")
            question = st.text_input("Ask about case with legal reference docs:")
            if st.button("Get Answer") and question:
                # Combine retrievers for RAG over case + samples
                rag_chain = build_rag_chain(case_vectorstore, api_key)  # Primary case context
                answer = rag_chain.invoke(f"Case context + legal references: {question}")
                st.markdown("### Answer")
                st.write(answer.content)
                
                # Sample-specific query
                sample_chain = build_rag_chain(sample_vectorstore, api_key)
                ref_answer = sample_chain.invoke(f"Legal references for: {question}")
                with st.expander("🗂️ Reference Docs Context"):
                    st.write(ref_answer.content)
        else:
            st.warning("No PDFs found in selected case folder")
    else:
        st.info("👆 Select/upload a case folder first and enter API key")

# Footer
st.markdown("---")
st.caption(f"Case root: {CASE_ROOT} | Sample refs: {SAMPLE_ROOT}")