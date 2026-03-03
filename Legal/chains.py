from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_groq import ChatGroq
import os

def format_docs(docs):
    """Format documents for prompt"""
    if not docs:
        return "No documents available"
    return "\n\n".join(doc.page_content for doc in docs)

def build_rag_chain(vectorstore=None, case_docs=None, api_key=None):
    """Build RAG chain with optional vectorstore and case docs"""
    
    # Default to case docs if no vectorstore
    retriever = vectorstore.as_retriever(search_kwargs={"k": 6}) if vectorstore else None
    
    prompt = ChatPromptTemplate.from_template("""
    You are a legal research assistant. Provide precise legal analysis.

    REFERENCE CONTEXT:
    {context}

    CASE DOCUMENTS:
    {case_context}

    QUESTION: {question}

    Provide a structured response:
    1. **Answer**: Direct answer to the question
    2. **Legal Basis**: Relevant legal principles/cases from context
    3. **Risks**: Potential legal risks
    4. **Recommendations**: Actionable advice

    Be concise and authoritative.
    """)
    
    llm = ChatGroq(
        groq_api_key=api_key or os.getenv("GROQ_API_KEY"), 
        temperature=0.1,
        model_name="llama3.1-70b-versatile"
    )
    
    # Build chain
    def get_context(input_dict):
        question = input_dict["question"]
        context_docs = []
        
        # Get context from vectorstore if available
        if retriever:
            context_docs.extend(retriever.invoke(question))
        
        return format_docs(context_docs)
    
    def get_case_context(input_dict):
        return format_docs(case_docs)
    
    chain = (
        {
            "context": get_context,
            "case_context": get_case_context,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return chain