# advanced_legal_app.py - PRODUCTION-READY: Legal case review with FIXED cache, timeouts, error handling
# Purpose: Upload case PDFs to organized folders, reference static legal docs, dual-context RAG queries/summaries
import os  # OS operations: env vars, paths
import streamlit as st  # Interactive web UI
from pathlib import Path  # Cross-platform file paths
from datetime import datetime  # Timestamp folder names
import uuid  # Unique case folder IDs
import shutil  # Copy uploaded files
import hashlib  # Stable cache hashing (FIX: prevents infinite loops)
from utils import extract_text_from_pdf, chunk_text, create_vector_store  # PDF → embeddings pipeline
from chains import build_rag_chain, build_summary_chain  # LCEL RAG/summary pipelines

print("🚀 App starting...")  # Debug: Console confirmation

# ======================================================
# PATH CONFIG: Case folders + static legal references
# ======================================================
CASE_ROOT = Path("C:/AIScript/Legal/Case_pdfs")  # Dynamic user cases
SAMPLE_ROOT = Path("C:/AIScript/Legal/Sample_Docs")  # Static templates (laws/contracts)

# Auto-create directories (parents=True handles nested paths)
CASE_ROOT.mkdir(parents=True, exist_ok=True)  
SAMPLE_ROOT.mkdir(parents=True, exist_ok=True)

# ======================================================
# API KEY: Load from C:\AIScript\.env (secure)
# ======================================================
from dotenv import load_dotenv
load_dotenv("C:/AIScript/.env", override=True)  # override=True refreshes changes
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")  # LangChain auto-detects this

# ======================================================
# UI SETUP: Wide layout for docs side-by-side
# ======================================================
st.set_page_config(page_title="Legal Case AI", layout="wide")
st.title("⚖️ Legal Case Review: Case Docs + Legal References")

# ======================================================
# SIDEBAR: Controls (persistent across tabs)
# ======================================================
st.sidebar.header("🔧 Configuration Panel")
api_key = st.sidebar.text_input(
    "🔑 Gemini API Key", 
    type="password", 
    value=GOOGLE_API_KEY or "",  # Pre-populate from .env
    help="Required for embeddings/LLM. Get from aistudio.google.com"
)
case_id = st.sidebar.text_input(
    "📋 Case ID", 
    placeholder="e.g., Smith_v_Jones_2026",
    help="Auto-generates folder name"
)
debug_mode = st.sidebar.checkbox(
    "🐛 Debug Mode (Disable Cache)", 
    help="Bypasses caching for troubleshooting"
)
if st.sidebar.button("🗑️ Clear Session", type="secondary"):
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    st.rerun()

# ======================================================
# MAIN TABS: Case upload/selection → Analysis
# ======================================================
tab1, tab2 = st.tabs(["📁 Case Management", "🔍 Analysis & Query"])

# TAB 1: CASE UPLOAD/SELECT ======================================================
with tab1:
    col1, col2 = st.columns([1, 1])  # Equal split
    
    with col1:
        st.markdown("### 1️⃣ **Upload New Case**")
        uploaded_pdf = st.file_uploader(
            "Select case PDF", 
            type=["pdf"], 
            help="Single PDF per case (multi-file support possible)"
        )
        
        # SAVE LOGIC: Create timestamped folder + copy PDF
        if uploaded_pdf and api_key and st.button("💾 **Save Case**", type="primary"):
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")  # e.g., 20260202_000456
            folder_name = f"{case_id or 'case'}_{timestamp}_{uuid.uuid4().hex[:8]}"
            folder_path = CASE_ROOT / folder_name
            folder_path.mkdir(exist_ok=True)  # Won't overwrite
            
            # Write uploaded file to disk
            pdf_path = folder_path / uploaded_pdf.name
            with open(pdf_path, "wb") as f:
                shutil.copyfileobj(uploaded_pdf, f)
            
            st.success(f"✅ **Case saved**: `{folder_path}`")
            st.session_state.current_case_folder = folder_path
            st.balloons()  # 🎉 Celebration effect
            st.rerun()  # Refresh tabs instantly
    
    with col2:
        st.markdown("### 2️⃣ **Select Existing Case**")
        case_folders = sorted([p for p in CASE_ROOT.iterdir() if p.is_dir()], reverse=True)
        if case_folders:
            selected_name = st.selectbox(
                "📂 Case Folders:",
                options=[f.name for f in case_folders],
                format_func=lambda x: f"📁 {x}"
            )
            selected_folder = CASE_ROOT / selected_name
            if selected_name and selected_folder != st.session_state.get("current_case_folder"):
                st.session_state.current_case_folder = selected_folder
                st.success(f"✅ **Loaded**: {selected_name}")
                st.rerun()
        else:
            st.warning("👆 **No cases yet** - Upload first!")

# TAB 2: ANALYSIS ENGINE (Case + References) ======================================================
with tab2:
    # PREREQUISITES CHECK
    if "current_case_folder" not in st.session_state:
        st.info("👈 **Select a case folder** from Tab 1")
    elif not api_key:
        st.error("🔑 **Enter API key** in sidebar")
    else:
        folder = st.session_state.current_case_folder
        st.caption(f"**Active Case**: `{folder.name}`")
        
        case_pdfs = list(folder.glob("*.pdf"))
        if not case_pdfs:
            st.error("❌ **No PDFs** in selected folder!")
        else:
            # ======================================
            # STEP 1: EXTRACT TEXT FROM CASE PDF(s)
            # ======================================
            if "case_text" not in st.session_state:
                st.markdown("### 🔄 **Processing Case Documents**")
                progress_bar = st.progress(0)
                case_text = ""
                
                for i, pdf_path in enumerate(case_pdfs):
                    st.info(f"Reading {pdf_path.name}...")
                    with open(pdf_path, 'rb') as pdf_file:
                        text = extract_text_from_pdf(pdf_file)
                    if text:
                        case_text += f"\n\n📄 {pdf_path.name}\n{'='*50}\n{text}"
                    
                    progress_bar.progress((i + 1) / len(case_pdfs))
                
                # Chunk for embeddings (smaller = faster, quota-safe)
                st.session_state.case_chunks = chunk_text(case_text)
                st.session_state.case_text = case_text  # Full text for preview
                st.success(f"✅ **Extracted {len(st.session_state.case_chunks)} chunks**")
            
            # TEXT PREVIEW
            with st.expander("📄 Preview Extracted Text (first 1000 chars)"):
                st.text_area("", st.session_state.case_text[:1000], height=150)
            
            # ======================================
            # STEP 2: CASE VECTORSTORE (Cache-safe)
            # ======================================
            st.markdown("### 🧠 **Vector Embeddings**")
            
            if debug_mode:
                st.info("🐛 **Debug mode**: Recreating embeddings...")
                case_vectorstore = create_vector_store(st.session_state.case_chunks, api_key)
            else:
                # FIXED: Stable hash prevents cache loops
                text_sample = st.session_state.case_text[:200]  # First 200 chars
                cache_key = f"case_vs_{hashlib.md5(text_sample.encode()).hexdigest()}"
                
                if cache_key not in st.session_state:
                    with st.spinner("🌐 Calling Gemini embeddings (10-30s)..."):
                        try:
                            st.session_state[cache_key] = create_vector_store(
                                st.session_state.case_chunks, api_key
                            )
                            st.success("✅ **Case embeddings cached**")
                        except Exception as e:
                            st.error(f"❌ Embedding error: {str(e)[:200]}")
                            st.info("💡 Try: smaller PDF, check quota, Debug mode")
                            st.stop()
                
                case_vectorstore = st.session_state[cache_key]
            
            # ======================================
            # STEP 3: STATIC REFERENCE DOCS
            # ======================================
            if "sample_vectorstore" not in st.session_state:
                st.info("📚 **Loading legal references**...")
                sample_texts = []
                sample_pdfs = list(SAMPLE_ROOT.glob("*.pdf"))
                
                for pdf_path in sample_pdfs:
                    with open(pdf_path, 'rb') as f:
                        text = extract_text_from_pdf(f)
                    if text:
                        sample_texts.append(f"LEGAL REFERENCE: {pdf_path.name}\n\n{text}")
                
                if sample_texts:
                    sample_chunks = chunk_text("\n\n".join(sample_texts))
                    st.session_state.sample_vectorstore = create_vector_store(sample_chunks, api_key)
                    st.success(f"✅ **{len(sample_pdfs)} reference docs** loaded")
                else:
                    st.warning("⚠️ **Sample_Docs empty** - Add legal PDFs!")
            
            sample_vectorstore = st.session_state.get("sample_vectorstore")
            
            # ======================================
            # STEP 4: SUMMARY & RAG QUERY
            # ======================================
            col_summary, col_query = st.columns(2)
            
            with col_summary:
                st.markdown("### 📋 **Case Summary**")
                if st.button("📝 **Generate Summary**", type="secondary", use_container_width=True):
                    with st.spinner("Summarizing..."):
                        summary_chain = build_summary_chain(case_vectorstore, api_key)
                        summary = summary_chain.invoke(
                            "Comprehensive case summary: parties, facts, key issues, dates"
                        )
                        st.markdown("**Summary:**")
                        st.write(summary.content)
            
            with col_query:
                st.markdown("### ❓ **Smart Query**")
                question = st.text_input(
                    "Ask about case + references:",
                    placeholder="What termination clauses apply? Cite legal standards."
                )
                
                if st.button("🚀 **Query Case + Law**", type="primary", use_container_width=True) and question:
                    with st.spinner("🔍 Searching case + references..."):
                        # CASE RAG (primary)
                        case_chain = build_rag_chain(case_vectorstore, api_key)
                        case_response = case_chain.invoke(question)
                        
                        st.markdown("### 🎯 **Case Answer**")
                        st.markdown(case_response.content)
                        
                        # REFERENCE RAG (contextual law)
                        if sample_vectorstore:
                            ref_chain = build_rag_chain(sample_vectorstore, api_key)
                            ref_response = ref_chain.invoke(f"Legal precedents for: {question}")
                            with st.expander("📚 **Legal References Used**"):
                                st.markdown(ref_response.content)

# ======================================================
# FOOTER: Status info
# ======================================================
st.markdown("---")
col1, col2, col3 = st.columns(3)
col1.metric("Case Folder", st.session_state.get("current_case_folder", "None"))
col2.metric("Case Chunks", len(st.session_state.get("case_chunks", [])))
col3.metric("Debug", "ON" if debug_mode else "OFF")

st.caption(f"**Paths**: Case=`{CASE_ROOT}` | Refs=`{SAMPLE_ROOT}`")