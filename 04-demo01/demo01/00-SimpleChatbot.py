import os
import ssl
import warnings
from typing import Annotated
from dotenv import load_dotenv
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_groq import ChatGroq
import httpx
import urllib3

urllib3.disable_warnings()
warnings.filterwarnings("ignore")

ssl._create_default_https_context = ssl._create_unverified_context

# HARDCODED API KEY (replace with yours)
# 1. Setup your API Key
load_dotenv('c:/AIScript/.env')  #load_dotenv()
GROQ_API_KEY=os.environ['GROQ_API_KEY']

class State(TypedDict):
    messages: Annotated[list, add_messages]

llm = ChatGroq(
    groq_api_key=GROQ_API_KEY,
    model_name="llama-3.1-8b-instant",
    temperature=0.7,
    http_client=httpx.Client(verify=False)
)

def chatbot(state: State):
    try:
        response = llm.invoke(state["messages"])
        return {"messages": [response]}
    except Exception as e:
        return {"messages": [{"role": "assistant", "content": f"Error: {e}"}]}

builder = StateGraph(State)
builder.add_node("chatbot", chatbot)
builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", END)
graph = builder.compile()

print("🤖 Chatbot Ready (quit to exit)")
while True:
    user_input = input("You: ").strip()
    if user_input.lower() in ['quit', 'exit']:
        break
    try:
        result = graph.invoke({"messages": [("user", user_input)]})
        print(f"AI: {result['messages'][-1].content}")
    except Exception as e:
        print(f"❌ {e}")
