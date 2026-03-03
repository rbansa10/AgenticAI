from pathlib import Path
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
import os

def load_all_pdfs(pdf_dir):
    """Load all PDFs from directory into Document objects"""
    docs = []
    pdf_dir = Path(pdf_dir)
    
    if not pdf_dir.exists():
        return docs
    
    for pdf_file in pdf_dir.rglob("*.pdf"):
        try:
            reader = PdfReader(pdf_file)
            text = "".join(page.extract_text() or "" for page in reader.pages)
            if text.strip():  
                docs.append(Document(
                    page_content=text, 
                    metadata={"source": str(pdf_file)}
                ))
        except Exception as e:
            print(f"Error loading {pdf_file}: {e}")
            continue
    
    return docs

def create_vectorstore(docs, persist_directory="faiss_index"):
    """Create persistent FAISS vectorstore from documents"""
    if not docs:
        raise ValueError("No documents provided")
    
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1500, 
        chunk_overlap=200
    )
    splits = splitter.split_documents(docs)
    
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    
    vectorstore = FAISS.from_documents(
        documents=splits,
        embedding=embeddings
    )
    
    # Save index
    Path(persist_directory).mkdir(exist_ok=True)
    vectorstore.save_local(persist_directory)
    
    return vectorstore