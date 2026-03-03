# ⚖️ LegalRAG - Legal Document RAG Assistant

AI-powered legal document analysis using **Retrieval-Augmented Generation (RAG)** with **Groq + Chroma + LangChain v0.2+**.

## 🚀 Quick Start (UV)

```powershell
# Clone & navigate
git clone <repo> LegalRAG
cd LegalRAG

# Install dependencies (10x faster than pip)
uv sync

# Copy your .env
cp .env.example .env
# Add: GROQ_API_KEY=your_key_here

# Run
uv run streamlit run app.py
