import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import streamlit as st
import os
from dotenv import load_dotenv
from pathlib import Path
import uuid
import httpx

from utils import load_all_pdfs, create_vectorstore
from chains import build_rag_chain

# ----------- CONFIG & PATHS -----------
load_dotenv("c:/AIScript/.env")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

st.set_page_config(layout="wide")
st.title("⚖️ Legal Case Manager + Smart Summary & Q&A")

if not GROQ_API_KEY:
    st.error("❌ c:/AIScript/.env → GROQ_API_KEY is missing")
    st.stop()

CASE_ROOT = Path("C:/AIScript/Legal/Case_pdfs")
CASE_ROOT.mkdir(exist_ok=True)

SAMPLE_ROOT = Path("C:/AIScript/Legal/Sample_Docs")
SAMPLE_ROOT.mkdir(exist_ok=True)

st.sidebar.success("✅ Groq Ready (llama-3.1-8b-instant)")

# ----------- HELPERS -----------

@st.cache_resource
def load_reference_store():
    """Vector store from SAMPLE_ROOT only."""
    sample_docs = load_all_pdfs(SAMPLE_ROOT)
    if not sample_docs:
        return None
    return create_vectorstore(sample_docs)

@st.cache_data(show_spinner=False)
def load_case_docs(case_folder: Path):
    """Load all PDFs for a specific case folder."""
    return load_all_pdfs(case_folder)

def build_combined_chain(case_folder: Path | None):
    """Build a RAG chain that uses Sample docs + selected Case docs."""
    # Load reference docs (sample)
    sample_store = load_reference_store()

    case_docs = []
    if case_folder is not None:
        case_docs = load_case_docs(case_folder)

    # Merge docs: Sample + Case
    all_docs = []
    if sample_store is None and not case_docs:
        return None, [], []

    # For simplicity, create a fresh vectorstore from raw docs each time
    # (sample_store is already a Chroma; we’ll instead reload raw docs)
    sample_docs = load_all_pdfs(SAMPLE_ROOT) if SAMPLE_ROOT.exists() else []
    all_docs = sample_docs + case_docs

    if not all_docs:
        return None, sample_docs, case_docs

    combined_store = create_vectorstore(all_docs)
    chain = build_rag_chain(combined_store, case_docs=case_docs, api_key=GROQ_API_KEY)
    return chain, sample_docs, case_docs

# ----------- UI LAYOUT -----------

tab1, tab2 = st.tabs(["📁 Case Manager", "🧠 Summary & Q&A"])

# ========== TAB 1: CASE MANAGER ==========
with tab1:
    st.header("Case Document Manager")

    col1, col2 = st.columns(2)

    # --- New Case ---
    with col1:
        st.subheader("➕ New Case")
        new_case_name = st.text_input("Case Name / ID")
        create_clicked = st.button("🚀 Create Case Folder")
        new_case_folder = None

        if create_clicked and new_case_name:
            case_id = str(uuid.uuid4())[:8]
            new_case_folder = CASE_ROOT / f"{case_id}_{new_case_name}"
            new_case_folder.mkdir(exist_ok=True)
            st.success(f"✅ Created: `{new_case_folder}`")
            st.info("Now upload PDFs for this case below.")
        elif create_clicked and not new_case_name:
            st.warning("Please enter a case name.")

        st.markdown("---")
        st.subheader("📤 Upload PDFs to New Case")
        uploaded_new = st.file_uploader(
            "Upload PDFs to the newly created case folder",
            type="pdf",
            accept_multiple_files=True,
            key="upload_new_case"
        )

        if uploaded_new and new_case_folder is not None:
            for up in uploaded_new:
                with open(new_case_folder / up.name, "wb") as f:
                    f.write(up.getvalue())
            st.success(f"✅ Uploaded {len(uploaded_new)} file(s) to `{new_case_folder.name}`")

    # --- Existing Cases ---
    with col2:
        st.subheader("📂 Existing Cases")
        cases = [p for p in CASE_ROOT.iterdir() if p.is_dir()]
        selected_case_name = None
        selected_case_folder = None

        if cases:
            selected_case_name = st.selectbox(
                "Select existing case",
                [p.name for p in cases],
                key="existing_case_select"
            )
            selected_case_folder = CASE_ROOT / selected_case_name

            if st.button("📂 Open Case Folder"):
                try:
                    os.startfile(selected_case_folder)
                except Exception:
                    st.info(f"Case folder path: `{selected_case_folder}`")

            st.subheader("📤 Upload PDFs to Selected Case")
            uploaded_existing = st.file_uploader(
                "Upload PDFs to selected case",
                type="pdf",
                accept_multiple_files=True,
                key="upload_existing_case"
            )

            if uploaded_existing and selected_case_folder is not None:
                for up in uploaded_existing:
                    with open(selected_case_folder / up.name, "wb") as f:
                        f.write(up.getvalue())
                st.success(f"✅ Uploaded {len(uploaded_existing)} file(s) to `{selected_case_folder.name}`")
        else:
            st.info("No existing cases yet – create one on the left.")

    st.markdown("---")
    st.markdown("**Reference Documents Folder:**")
    st.code(str(SAMPLE_ROOT))

# ========== TAB 2: SUMMARY & Q&A ==========
with tab2:
    st.header("🧠 Case Summary & Q&A")

    # Choose which case to analyze (or None)
    cases = [p for p in CASE_ROOT.iterdir() if p.is_dir()]
    case_choice = st.selectbox(
        "Choose case for analysis (Sample docs are always included by default):",
        ["None (only Sample Docs)"] + [p.name for p in cases],
        key="analysis_case_select"
    )

    if case_choice == "None (only Sample Docs)":
        active_case_folder = None
    else:
        active_case_folder = CASE_ROOT / case_choice

    # Build combined chain (Sample + Case)
    with st.spinner("🔄 Loading documents and building retrieval chain..."):
        chain, sample_docs, case_docs = build_combined_chain(active_case_folder)

    if chain is None:
        st.warning("No PDFs found in Sample_Docs or selected case. Please add some PDFs first.")
    else:
        # ---- SECTION 1: Auto Summary ----
        st.subheader("📋 Auto Summary of the Case (with References)")
        if st.button("✨ Generate Case Summary"):
            try:
                summary_prompt = (
                    "You are a legal assistant. Using ALL available documents "
                    "(both reference documents and case-specific documents), "
                    "generate a clear, structured summary with sections:\n"
                    "1. Background / Facts\n"
                    "2. Key Legal Issues\n"
                    "3. Applicable Laws / Precedents\n"
                    "4. Risks & Exposure\n"
                    "5. Recommended Next Steps\n"
                    "Keep it concise, but well-structured and readable for a lawyer."
                )
                with st.spinner("🧠 Creating summary from Sample + Case docs..."):
                    summary = chain.invoke(summary_prompt)
                st.markdown(summary)
            except Exception as e:
                st.error(f"Error while generating summary: {e}")

        st.markdown("---")

        # ---- SECTION 2: Q&A ----
        st.subheader("❓ Ask Questions About This Case")
        user_q = st.text_input(
            "Ask a legal question about the case or reference documents:",
            placeholder="e.g., What are the main termination risks for the client?"
        )

        col_q1, col_q2 = st.columns([1, 3])
        with col_q1:
            ask_btn = st.button("🔍 Answer Question")
        with col_q2:
            beautify = st.checkbox("Generate a more elaborate, 'beautiful' answer (longer, formatted)", value=True)

        if ask_btn and user_q:
            try:
                if beautify:
                    q_prompt = (
                        "You are an experienced legal counsel. Using the combined context from reference and case "
                        "documents, provide a detailed, well-structured answer to the question below.\n"
                        "Use headings, bullet points, and short paragraphs where appropriate.\n\n"
                        f"QUESTION: {user_q}"
                    )
                else:
                    q_prompt = (
                        "Answer succinctly, focusing only on the most relevant legal points.\n"
                        f"QUESTION: {user_q}"
                    )

                with st.spinner("📚 Reading documents and drafting answer..."):
                    answer = chain.invoke(q_prompt)
                st.markdown(answer)
            except Exception as e:
                st.error(f"Error while answering question: {e}")

        st.caption(
            "By default, both reference documents from Sample_Docs and the selected case documents are used "
            "for summaries and Q&A."
        )
