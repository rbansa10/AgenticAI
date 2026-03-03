from pathlib import Path
from pypdf import PdfReader
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter  # FIXED
from langchain_core.documents import Document  # FIXED
# Line 3: change to
from langchain_community.vectorstores import FAISS

# In create_vectorstore():
return FAISS.from_documents(splits, embeddings)

def load_all_pdfs(pdf_dir):
    docs = []
    pdf_dir = Path(pdf_dir)
    for pdf_file in pdf_dir.rglob("*.pdf"):
        try:
            reader = PdfReader(pdf_file)
            text = "".join(page.extract_text() or "" for page in reader.pages)
            docs.append(Document(page_content=text, metadata={"source": str(pdf_file)}))
        except:
            continue
    return docs

def create_vectorstore(docs):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=200)
    splits = splitter.split_documents(docs)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return Chroma.from_documents(splits, embeddings)
