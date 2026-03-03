# Legal Document Review App (LangChain + LCEL + RAG)

-Main datasource https://lawcommissionofindia.nic.in/law-commission-reports/ we have many links like https://lawcommissionofindia.nic.in/report_twentysecond/ which has pdf download link for multiple pdf

C:\AIScript\Legal\
├── Sample_Docs/     # Reference PDFs
├── Case_pdfs/       # User case PDFs  
├── app.py
├── chains.py
├── utils.py
└── .env

✅ Auto-loads all PDFs from Sample_Docs/

✅ Upload case PDFs to Case_pdfs/ or drag-drop

✅ Structured legal responses (Answer + Basis + Risks + Recs)

✅ Toggle reference vs case docs

✅ Persistent vector store (.chroma_db/)

✅ Local embeddings (no API costs)
uv add streamlit
## Features
- Upload legal PDF documents (contracts, NDAs, agreements)
- PDF text extraction (PyPDF2)
- Text chunking + embedding (Gemini text-embedding-004)
- FAISS vector database for semantic search
- RAG-based question answering (Gemini 1.5 Flash)
- Automatic document summarization
- Streamlit web UI with session state
- Secure API key input

## How to Run

1. Clone the repo
2. Install dependencies
   pip install -r requirements.txt

3. Run streamlit app:
   streamlit run app.py

4. Enter your Gemini API key

5. Upload a legal PDF and start querying!

## Sample Questions
- "What are the termination terms?"
- "What is the confidentiality duration?"
- "List the obligations of the vendor."


Uploading PDFs
✔ Extracting text
✔ Chunking + embedding
✔ FAISS vector store
✔ RAG Question Answering
✔ LCEL-based chains
✔ Summarization
✔ Clean Streamlit UI