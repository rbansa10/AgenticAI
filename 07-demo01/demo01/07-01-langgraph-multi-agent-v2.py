import os
from typing import TypedDict, Literal
from langgraph.graph import StateGraph, END, START
from langchain_community.tools import DuckDuckGoSearchRun, DuckDuckGoSearchResults
from langchain.agents import create_agent  #create_react_agent
# from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from dotenv import load_dotenv

print("Import successful, all libraries loaded......")
# --- Load Environment Variables ---
load_dotenv('c:/AISCRIPT/.env')
# GOOGLE_API_KEY=os.environ["GOOGLE_API_KEY"]
# GROQ_API_KEY=os.environ["GROQ_API_KEY"] 

# --- Initialize LLM ---
# llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", temperature=0.7)
llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0, max_tokens=2000, verbose=True)
print("LLM Initialized........")
# --- Define Shared State ---
class AgentState(TypedDict):
    user_query: str
    answer: str

# --- Define Math Agent ---
def math_agent(state: AgentState) -> str:
    """
    A math-solving agent that uses the LLM to process and solve math problems.

    Args:
        state (AgentState): Contains the user's query.

    Returns:
        dict: Updated state with the computed answer from the LLM.
    """
    print("--- In Math Node ---> Received State:", state)
    prompt = f"Solve this math problem and return only the answer: {state['user_query']}"
    response = llm.invoke(prompt)
    print("Math Agent Response:", '\n',response.content.strip())
    return {**state, "answer": response.content.strip()}

# --- Define Search Agent ---
def search_agent(state: AgentState) -> str:
    """
    Executes a ReAct-style agent that processes a user query.

    This function takes the current state (which includes the user's question),
    creates an agent using a large language model and the `Duckduckgo` tool,
    then runs the agent to get a response. The final answer is returned as updated state.

    Args:
        state (AgentState): A dictionary with the user's query.

    Returns:
        dict: Updated state with the generated answer.
    """
    print("--- In Search Node --->Received State:", state)

    search_tool = DuckDuckGoSearchRun()
    system_prompt = """You are a research assistant. Always use the duckduckgo_search tool for current information.
                                        Provide concise answers based on the search results only"""
    agent = create_agent(tools=[search_tool], model=llm, system_prompt=system_prompt,)
    
    config = {"recursion_limit": 10}
    response = agent.invoke({"messages": [{"role": "user", "content": state["user_query"]}]}, 
                            config=config)
    
    print("Search Agent Response:", "\n", response["messages"][-1].content)
    return {**state, "answer": response["messages"][-1].content}

# print(search_agent.__doc__)
# --- Define Router Agent ---
def userInput(state: AgentState) -> str:
    """
    Captures a user query from the command line and updates the state.

    This function acts as an input node in the LangGraph workflow. It prompts the user
    to enter a query via the console, then stores that input in the shared state under
    the 'user_query' key.

    Args:
        state (AgentState): The current state dictionary (can be empty or partially filled).

    Returns:
        dict: Updated state containing the user's query.
    """
    print("--- In UserInput Node ---Received state:", state)
    user_query = input("Input user query: ")
    return {**state, "user_query": user_query}

# --- Define Agents DocString ---
agent_docs = {
    "search_agent": search_agent.__doc__,
    "math_agent": math_agent.__doc__
}

# --- Define Routing Logic ---
def routing_logic(state: AgentState) -> Literal["math_agent", "search_agent"]:
    """
    Uses the LLM to choose between 'math_agent' and 'search_agent'
    based on the intent of the user query and the agents' docstrings.

    Args:
        state (AgentState): The current state containing the user query.

    Returns:
        str: The name of the next node to route to.
    """
    prompt = f"""
    You are a router agent. Your task is to choose the best agent for the job.
    Here is the user query: {state['user_query']}

    You can choose from the following agents:
    - math_agent: {agent_docs['math_agent']}
    - search_agent: {agent_docs['search_agent']}

    Which agent should handle this query? Respond with just the agent name.
    """
    print("--- In Routing logic ---> Received State:", state)
    response = llm.invoke(prompt)
    decision = response.content.strip().lower()
    print("Routing Decision:", decision)
    return "math_agent" if "math" in decision else "search_agent"


print("before building the graph........")
# --- Build the Graph ---
workflow = StateGraph(AgentState)
workflow.add_node("userInput", userInput)
workflow.add_node("search_agent", search_agent)
workflow.add_node("math_agent", math_agent) # Adds the math agent to the flow

workflow.add_edge(START, "userInput")
workflow.add_conditional_edges("userInput", routing_logic)
workflow.add_edge("search_agent", END)
workflow.add_edge("math_agent", END)

app = workflow.compile()


# graphBytes = app.get_graph().draw_mermaid_png()
# with open("langgraph-multi-agent.png", "wb") as f:
#     f.write(graphBytes)
print(app.get_graph().draw_ascii())

# --- Run the App ---
if __name__ == "__main__":
    final_state = app.invoke({})
    result = final_state['answer']

    print("\n--- Final Answer ---")
    print(result)
