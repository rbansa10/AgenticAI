import gradio as gr
import os
from dotenv import load_dotenv
from pathlib import Path
import uuid

load_dotenv('c:/AIScript/.env')
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

CASE_ROOT = Path("C:/AIScript/LegalRAG/Case_pdfs")
CASE_ROOT.mkdir(exist_ok=True)
SAMPLE_ROOT = Path("C:/AIScript/LegalRAG/Sample_Docs")
SAMPLE_ROOT.mkdir(exist_ok=True)

def create_case(case_name):
    """Create case folder with UUID"""
    case_id = str(uuid.uuid4())[:8]
    case_folder = CASE_ROOT / f"{case_id}_{case_name}"
    case_folder.mkdir(exist_ok=True)
    return f"✅ **Case Created:** `{case_folder.name}`\n📁 **Path:** `{case_folder}`\n💡 Upload PDFs to this folder!"

def get_cases():
    """Get list of case folders"""
    cases = [p.name for p in CASE_ROOT.iterdir() if p.is_dir()]
    return cases if cases else ["No cases created yet"]

def chat_legal(message, history):
    """Simple legal chat using Groq"""
    try:
        from langchain_groq import ChatGroq
        llm = ChatGroq(
            groq_api_key=GROQ_API_KEY, 
            model="llama-3.1-8b-instant",
            temperature=0.1
        )
        response = llm.invoke(f"You are a legal analyst. Provide structured analysis: {message}")
        return response.content
    except Exception as e:
        return f"❌ Error: {str(e)}"

# ========== GRADIO UI ==========
with gr.Blocks(title="LegalRAG", theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
    # ⚖️ **LegalRAG** - Legal Document Analyzer
    **Folders:** `C:/AIScript/LegalRAG/Case_pdfs` & `Sample_Docs`
    """)
    
    with gr.Tab("📁 Case Manager"):
        gr.Markdown("### Create New Case")
        with gr.Row():
            case_name = gr.Textbox(
                label="Case Name", 
                placeholder="Contract_Dispute_2026"
            )
            create_btn = gr.Button("🚀 Create Case", variant="primary")
        
        status = gr.Markdown()
        
        gr.Markdown("### Existing Cases")
        cases_dropdown = gr.Dropdown(
            choices=get_cases(),
            label="Select Case"
        )
    
    with gr.Tab("💬 Legal Chat"):
        gr.Markdown("**Chat with legal assistant** (Groq Llama 3.1 8B)")
        chatbot = gr.Chatbot(height=500)
        msg = gr.Textbox(
            label="Legal Question", 
            placeholder="What are the termination clauses risks?",
            scale=7
        )
        send_btn = gr.Button("Send", variant="primary")
        clear_btn = gr.Button("Clear Chat")
    
    # Events
    create_btn.click(
        create_case, 
        inputs=case_name, 
        outputs=status
    )
    send_btn.click(
        chat_legal, 
        inputs=[msg, chatbot], 
        outputs=[msg, chatbot]
    )
    msg.submit(
        chat_legal, 
        inputs=[msg, chatbot], 
        outputs=[msg, chatbot]
    )
    clear_btn.click(
        lambda: None, None, chatbot
    )

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=True
    )