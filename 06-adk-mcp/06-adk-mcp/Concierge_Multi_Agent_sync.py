import asyncio
from dotenv import load_dotenv
from google.adk.agents import Agent, LlmAgent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService, Session
from google.adk.planners import BuiltInPlanner
from google.genai.types import Content, Part
from google.genai import types
import requests
from adkUtils_sync import run_agent_query

load_dotenv('c:/AISCRIPT/.env', override=True)

# --- 1. Define the Tools ---

def get_live_weather(city: str) -> str:
    """Fetches real-time weather data for a city."""
    try:
        response = requests.get(f"https://wttr.in/{city}?format=j1")
        response.raise_for_status()
        data = response.json()
        current = data['current_condition'][0]
        return f"Current weather in {city}: {current['weatherDesc'][0]['value']}, {current['temp_C']}°C."
    except Exception:
        return f"Weather data for {city} is currently unavailable."

def get_city_info(city: str) -> str:
    """Retrieves a summary of a city from Wikipedia."""
    try:
        url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{city.replace(' ', '_')}"
        response = requests.get(url)
        response.raise_for_status()
        return response.json().get('extract', 'No info found.')
    except Exception:
        return f"Could not find historical data for {city}."

# --- 2. Define Specialized Sub-Agents ---

# Note: The 'description' is vital! It's how the Coordinator knows when to call them.
weather_expert = Agent(
    name="weather_expert",
    model="gemini-2.5-flash-lite",
    instruction="You are a meteorologist. Provide clear weather updates using your tools.",
    description="Specialist in current weather conditions and forecasts.",
    tools=[get_live_weather],
    planner=BuiltInPlanner(
        thinking_config=types.ThinkingConfig(
            include_thoughts=True,
            thinking_budget=1024,
        )
    )
)

city_historian = Agent(
    name="city_historian",
    model="gemini-2.5-flash-lite",
    instruction="You are a historian. Provide interesting cultural and historical facts about cities.",
    description="Specialist in city history, landmarks, and cultural facts.",
    tools=[get_city_info],
    planner=BuiltInPlanner(
        thinking_config=types.ThinkingConfig(
            include_thoughts=True,
            thinking_budget=1024,
        )
    )
)

# --- 3. Define the Coordinator (The Router) ---

# The LlmAgent uses its own reasoning to delegate tasks to the sub_agents.
concierge_coordinator = LlmAgent(
    name="concierge_coordinator",
    model="gemini-2.5-flash-lite",
    instruction="""
    You are the head concierge. Your job is to orchestrate travel requests.
    - For weather-related queries, delegate to the weather_expert.
    - For history or general info queries, delegate to the city_historian.
    - If a request covers both, call both agents sequentially.
    - Once you have the information from your specialists, provide a polite final summary.
    """,
    sub_agents=[weather_expert, city_historian],
    planner=BuiltInPlanner(
        thinking_config=types.ThinkingConfig(
            include_thoughts=True,
            thinking_budget=1024,
        )
    )
)

print(f"🧞 Agents '{concierge_coordinator.name}', '{weather_expert.name}' and '{city_historian.name}' are created and ready!")

# create_session method works ONLY in async mode. Hence the need for this separate function get_session
async def get_session(agent: Agent, session_service: InMemorySessionService, user_id: str):
    session = await session_service.create_session(
        app_name=agent.name,
        user_id=user_id
    )
    return session

my_user_id = "adk_adventurer_001"
# Create Session Service and Create a new, single-use session for this query
session_service = InMemorySessionService()
session = asyncio.run(get_session(concierge_coordinator, session_service, my_user_id))


# 3. Putting it all together...calling the agent with query
query = "I'm thinking of visiting New York.  Tell me a bit about its history and what's the weather today?"
print(f"🗣️ User Query: '{query}'")
final_response = run_agent_query(concierge_coordinator, session_service, session, query, my_user_id)
print('-------------------------------------------------------\n',final_response)
