import os
from pathlib import Path
from dotenv import load_dotenv
from llama_index.core import StorageContext, SimpleDirectoryReader, VectorStoreIndex
from llama_index.core import Document, Settings
from llama_index.llms.gemini import Gemini
from llama_index.llms.groq import Groq
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# --- 1. Setup & Configuration ---
load_dotenv('c:/codellm/.env')
GOOGLE_API_KEY=os.getenv('GOOGLE_API_KEY')
HF_TOKEN=os.getenv("HUGGINGFACEHUB_API_TOKEN")
GROQ_API_KEY=os.getenv("GROQ_API_KEY")

# Configure global settings (New LlamaIndex v0.10+ standard). This avoids passing 'llm' and 'embed_model' to every function
# Settings.llm = Gemini(model_name="models/gemini-2.5-flash-lite", api_key=GOOGLE_API_KEY)
Settings.llm = Groq(model="llama-3.1-8b-instant", api_key=GROQ_API_KEY)
print("Setting the embed_model to all-MiniLM-L6-v2")
Settings.embed_model = HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")
print("Embedding model setting done...")

uber_pdf_filepath = Path("./uber_2021.pdf")
lyft_pdf_filepath = Path("./lyft_2021.pdf")
documents = SimpleDirectoryReader(input_files=[lyft_pdf_filepath]).load_data()
print("Document loaded...building index")
index = VectorStoreIndex.from_documents(documents)  # Uses the Settings.llm and Settings.embed_model defined above

query_engine = index.as_query_engine(similarity_top_k=5) # similarity_top_k=5 retrieves the 5 most relevant rows

print("\n--- Simple RAG Ready ---")
print("Ask questions from the document contents or 'exit' to quit.\n")

while True:
    user_input = input("Query: ").strip()
    
    if user_input.lower() == 'exit':
        print("Goodbye!")
        break
    
    if not user_input:
        continue

    try:
        # The query engine retrieves context and generates an answer
        response = query_engine.query(user_input)
        print(f"\nAnswer: {response}\n")
    except Exception as e:
        print(f"Error: {e}")

# When you create a VectorStoreIndex in LlamaIndex using the from_documents method, 
# the default node parser/text splitter used automatically is the SentenceSplitter. 

# Key Details of the Default Splitter
# Class Name: SentenceSplitter
# Default Behavior: 
# It attempts to split documents into chunks while respecting sentence and paragraph boundaries, 
# which helps maintain semantic integrity within each chunk.
# Default Parameters:
# chunk_size: The default size for chunks is 1024 tokens.
# chunk_overlap: A default overlap of 20 tokens is used between consecutive chunks.
# separator / paragraphSeparator: It intelligently uses various separators (like newline characters, spaces) to maintain coherent text chunks. 