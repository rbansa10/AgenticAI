import os
from crewai import Agent, Task, Crew, Process, LLM
from crewai_tools import SerperDevTool, ScrapeWebsiteTool
from dotenv import load_dotenv

# =============================================================================
# 1. CONFIGURATION
# =============================================================================
load_dotenv('c:/codellm/.env', override=True)
# os.environ["SERPER_API_KEY"] = "YOUR_SERPER_API_KEY"

# Initialize Native CrewAI LLM
# llm = LLM(model="gemini/gemini-2.5-flash-lite",api_key=os.getenv("GOOGLE_API_KEY"), temperature=0.7)
# llm = LLM(model="huggingface/deepseek-ai/DeepSeek-V3.2",api_key=os.getenv("HUGGINGFACEHUB_API_TOKEN"), 
#           max_tokens=2048)
# from langchain_groq import ChatGroq
# llm = ChatGroq(model="groq/qwen/qwen3-32b", api_key=os.getenv("GROQ_API_KEY")) #"groq/llama-3.3-70b-versatile"
llm = LLM(model="groq/qwen/qwen3-32b", api_key=os.getenv("GROQ_API_KEY")) #"groq/llama-3.3-70b-versatile"
# =============================================================================
# 2. TOOLS
# =============================================================================
search_tool = SerperDevTool()
scrape_tool = ScrapeWebsiteTool()

# =============================================================================
# 3. AGENTS
# =============================================================================
researcher = Agent(
    role='Senior Tech Researcher',
    goal='Uncover cutting-edge developments in {topic}',
    backstory="You are an expert at searching the web to find emerging trends.",
    verbose=True,
    allow_delegation=False,
    tools=[search_tool, scrape_tool],
    llm=llm
)

analyst = Agent(
    role='Data Analyst',
    goal='Analyze research findings for patterns.',
    backstory="You take raw data and turn them into structured insights.",
    verbose=True,
    allow_delegation=False,
    tools=[scrape_tool],
    llm=llm
)

writer = Agent(
    role='Tech Content Writer',
    goal='Write a compelling blog post on {topic}.',
    backstory="You write engaging content for a technical audience.",
    verbose=True,
    allow_delegation=False,
    tools=[],
    llm=llm
)

# =============================================================================
# 4. TASKS
# =============================================================================
task_research = Task(
    description=(
        "Search for the top 3 trends in 'AI Agent Frameworks' for 2026. "
        "Focus on tools like CrewAI and AutoGen. Find articles and read them."
    ),
    expected_output="A summary of 3 key trends with source URLs.",
    agent=researcher
)

task_analysis = Task(
    description=(
        "Review the research. Identify pros/cons of each trend and "
        "determine the best one for technical folks"
    ),
    expected_output="An analysis report with a 'Best for Techies' verdict.",
    agent=analyst,
    context=[task_research]
)

task_writing = Task(
    description="Write a 300-word blog post based on the analysis.",
    expected_output="A markdown-formatted blog post.",
    agent=writer,
    context=[task_analysis],
    output_file='blog_post.md'  # <--- This saves the result to a file
)

# =============================================================================
# 5. CREW (HIERARCHICAL)
# =============================================================================
crew = Crew(
    agents=[researcher, analyst, writer],
    tasks=[task_research, task_analysis, task_writing],
    process=Process.hierarchical, 
    manager_llm=llm,
    verbose=True,
    max_rpm=3
)

# =============================================================================
# 6. EXECUTION
# =============================================================================
print("### Starting the Crew ###")
result = crew.kickoff()

print("\n\n########################")
print("## FINAL RESULT ##")
print("########################\n")
print(f"Task completed! Check your folder for 'blog_post.md'.\n")
print(result)