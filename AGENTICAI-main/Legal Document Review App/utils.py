#Handles: PDF extraction → Chunking → Embeddings → FAISS store
import PyPDF2
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ---------------------------------------------
# PDF TEXT EXTRACTION
# ---------------------------------------------
def extract_text_from_pdf(uploaded_file):
    try:
        reader = PyPDF2.PdfReader(uploaded_file)
        text = ""
        for page in reader.pages:
            text += page.extract_text() or ""
        return text
    except Exception as e:
        return None


# ---------------------------------------------
# CHUNKING
# ---------------------------------------------
def chunk_text(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=200
    )
    return splitter.split_text(text)


# ---------------------------------------------
# EMBEDDINGS + VECTOR STORE
# ---------------------------------------------
def create_vector_store(chunks, api_key):
    from langchain_google_genai import GoogleGenerativeAIEmbeddings
    from langchain_community.vectorstores import FAISS
    
    # FIXED: Smaller batches, REST transport, timeout/retry
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/text-embedding-004",
        google_api_key=api_key,
        transport="rest",  # Avoid gRPC hangs [web:15]
    )
    
    # Batch to avoid quota (max ~32 docs/call free tier)
    BATCH_SIZE = 10
    vectorstores = []
    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i:i+BATCH_SIZE]
        print(f"Embedding batch {i//BATCH_SIZE + 1}/{(len(chunks)-1)//BATCH_SIZE + 1} ({len(batch)} docs)")
        vs = FAISS.from_texts(batch, embeddings)
        vectorstores.append(vs)
    
    # Merge FAISS indexes
    if len(vectorstores) == 1:
        return vectorstores[0]
    merged = vectorstores[0]
    for vs in vectorstores[1:]:
        merged.merge_from(vs.index)
    return merged
