from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.schema.runnable import RunnablePassthrough
from langchain_groq import ChatGroq
import os

def build_rag_chain(vectorstore, case_docs=None, api_key=None):
    retriever = vectorstore.as_retriever(search_kwargs={"k": 6})
    
    prompt = ChatPromptTemplate.from_template("""
    Legal analysis based on:
    CONTEXT: {context}
    
    CASE DOCS: {case_context}
    
    QUESTION: {question}
    
    Answer structure:
    1. Answer
    2. Legal Basis  
    3. Risks
    4. Recommendations
    """)
    
    llm = ChatGroq(groq_api_key=api_key or os.getenv("GROQ_API_KEY"), temperature=0.1)
    
    def format_docs(docs):
        return "\n\n".join(d.page_content for d in docs) if docs else "No docs"
    
    chain = (
        {
            "context": retriever | format_docs,
            "case_context": lambda x: format_docs(case_docs),
            "question": RunnablePassthrough()
        } | prompt | llm | StrOutputParser()
    )
    return chain