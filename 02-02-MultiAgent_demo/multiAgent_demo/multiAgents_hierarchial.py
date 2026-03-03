import os
from crewai import Agent, Task, Crew, Process, LLM
from dotenv import load_dotenv
load_dotenv('c:/codellm/.env')

# 1. Configure the llm

# llm = LLM(model="gemini/gemini-2.5-flash-lite",api_key=os.getenv("GEMINI_API_KEY"), temperature=0.7)
llm = LLM(model="huggingface/deepseek-ai/DeepSeek-V3.2",api_key=os.getenv("HUGGINGFACEHUB_API_TOKEN"), 
          max_tokens=2048)
# from langchain_groq import ChatGroq
# llm = ChatGroq(model="groq/qwen/qwen3-32b") #"groq/llama-3.3-70b-versatile"

# 2. Define the Specialist "Worker" Agents
# Note: Workers do not need 'allow_delegation' in hierarchical mode as the manager handles it.
researcher = Agent(
    role='Senior Research Analyst',
    goal='Uncover cutting-edge developments in {topic}',
    backstory='You are an expert at identifying emerging trends and market shifts.',
    llm=llm,
    verbose=True
)

writer = Agent(
    role='Content Strategist',
    goal='Create a compelling executive summary on {topic}',
    backstory='You specialize in turning complex technical data into readable reports.',
    llm=llm,
    verbose=True
)

# 3. Define the Tasks
# In hierarchical mode, tasks are not strictly pre-assigned; the manager delegates them.
task1 = Task(
    description='Analyze the latest 2026 trends for {topic}.',
    expected_output='A list of 5 key bullet points summarizing the current landscape.',
    agent=researcher
)

task2 = Task(
    description='Write a professional summary based on the research findings.',
    expected_output='A 3-paragraph markdown report.',
    agent=writer
)

# 4. Define the Crew with Hierarchical Process
# The 'manager_llm' is mandatory for this mode.
project_crew = Crew(
    agents=[researcher, writer],
    tasks=[task1, task2],
    process=Process.hierarchical,
    manager_llm=llm,
    verbose=True
)

# 5. Kickoff the Workflow
result = project_crew.kickoff(inputs={'topic': 'AI Agentic Workflows in 2026'})
print(result)
