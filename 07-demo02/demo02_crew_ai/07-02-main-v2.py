import os
from dotenv import load_dotenv
import yfinance as yf
# from duckduckgo_search import DDGS
from ddgs import DDGS
from crewai import Agent, Task, Crew, LLM
from crewai.tools import BaseTool, tool
# from crewai_tools import tool
# from pydantic import BaseModel, Field
# from typing import Type

print("Import complete...")
# Load API keys (replace with your key or set in .env)
load_dotenv('c:/codellm/.env', override=True)
GROQ_API_KEY=os.getenv('GROQ_API_KEY')
GOOGLE_API_KEY=os.getenv('GOOGLE_API_KEY')
HF_TOKEN=os.getenv('HUGGINGFACEHUB_API_TOKEN')

# Define the LLM
# llm = LLM(model="huggingface/deepseek-ai/DeepSeek-V3", api_key=HF_TOKEN, max_tokens=1024)
# llm = LLM(model="groq/llama-3.1-8b-instant", api_key=GROQ_API_KEY,max_tokens=1000)
llm = LLM(model="gemini/gemini-2.5-flash-lite",  api_key=GOOGLE_API_KEY, max_tokens=1000)

print("LLM defined...")

# Define Tools
@tool
def stock_news_searcher(query: str) -> str:
    """
    Search for the latest news and updates about a stock using DuckDuckGo.
    
    Args:
        query: Search query for stock news (e.g., 'AAPL latest news', 'Tesla stock updates')
    """
    with DDGS() as ddgsearch:
        results = ddgsearch.text(query, max_results=2)  # Limit to 2 results to reduce output
        return "\n".join([r['body'] for r in results])

@tool
def yahoo_finance_tool(ticker: str) -> str:
    """
    Get the latest 1-month stock price history for a given ticker using yFinance.
    
    Args:
        ticker: Stock ticker symbol (e.g., 'AAPL' for Apple Inc.)
    """
    stock = yf.Ticker(ticker)
    hist = stock.history(period="1mo")
    return hist.tail(5).to_string()  # Limit to last 5 rows for concise output

# Define Agents

stock_analyst = Agent(
    role='Stock Analyst',
    goal='Analyze the provided stock data and news',
    backstory='Expert in financial trends, macro indicators, and company performance',
    verbose=True,  # Keep agent verbose for debugging, but we'll adjust Crew verbose
    allow_delegation=False,
    tools=[],
    llm=llm,
    max_iter=5,              # Stop after 5 iterations
    max_rpm=5,               # Never exceed 5 calls per minute
    max_execution_time=60,    # Stop after 60 seconds
)

report_writer = Agent(
    role='Report Generator',
    goal='Write investor-friendly summaries of stock analysis',
    backstory='Professional writer with expertise in finance reporting',
    verbose=True,
    allow_delegation=False,
    tools=[],
    llm=llm,
    max_iter=5,              # Stop after 5 iterations
    max_rpm=5,               # Never exceed 5 calls per minute
    max_execution_time=60,    # Stop after 60 seconds
)

print("Agents defined...")
# Create Tasks

search_task = Task(
    description="Search the latest news and updates for the stock {stock}. Don't go into a loop, access the news available at the first hit.",
    # description="""for a given stock: {stock}, search latest news and updates using DuckDuckGo.
    #                Restrict the search to sites 'Reuters.in' and 'Screener.in' only.
    #                Don't go into a loop, access the news available at the first hit""",
    expected_output="Summarized news highlights for the stock",
    agent=stock_analyst,
    tools=[stock_news_searcher]
)

analysis_task = Task(
    description="""for a given ticker: {ticker} fetch the data from yfinance and Analyze price trends.
                    Use only this data for your analysis""",
    expected_output="Key trends and technical highlights for retrieved data.",
    agent=stock_analyst,
    tools=[yahoo_finance_tool]
)

report_task = Task(
    description="Write a clean investor report using previous analysis and news insights.",
    expected_output="Concise report with market summary and investment outlook.",
    agent=report_writer
)

# Assemble the Crew
print("Tasks defined...Assembling the Crew...")
crew = Crew(
    agents=[stock_analyst, report_writer],
    tasks=[search_task, analysis_task, report_task],
    verbose=False  # Set to False to reduce rich console output and avoid RecursionError
)

# Run the Agent Crew
print("Starting the Crew...")
inputs = {"ticker": "TCS.NS", "stock": "TCS"}
result = crew.kickoff(inputs=inputs)

# Output the result
with open("finalReport.md", "w") as f:
    f.write(str(result))

# print("\n📊 Final Stock Analysis Report:\n")
# print(result)

# print("\n🤖 Crew usage", crew.usage_metrics)