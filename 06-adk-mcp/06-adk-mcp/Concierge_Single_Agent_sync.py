import os
import requests
import asyncio
import json
from dotenv import load_dotenv
from google.adk.agents import Agent
from google.adk.sessions import InMemorySessionService, Session
from google.adk.planners import BuiltInPlanner
from google.genai import types
from adkUtils_sync import run_agent_query

load_dotenv('c:/AISCRIPT/.env', override=True)

# 1. Define Actual Tools using real-world APIs
def get_live_weather(city: str) -> str:
    """
    Fetches real-time weather data for a city using the wttr.in service.
    Args:
        city: The name of the city to check.
    """
    try:
        response = requests.get(f"https://wttr.in/{city}?format=j1")
        response.raise_for_status()
        data = response.json()
        
        current = data['current_condition'][0]
        temp = current['temp_C']
        desc = current['weatherDesc'][0]['value']
        
        return f"The current weather in {city} is {desc} with a temperature of {temp}°C."
    except Exception as e:
        return f"Could not fetch weather for {city}. Error: {str(e)}"

def get_city_info(city: str) -> str:
    """
    Retrieves a real-time summary of a city from Wikipedia.
    Args:
        city: The name of the city to research.
    """
    try:
        url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{city.replace(' ', '_')}"
        response = requests.get(url)
        response.raise_for_status()
        data = response.json()
        return f"Facts about {city}: {data.get('extract', 'No summary available.')}"
    except Exception as e:
        return f"Could not find information for {city} on Wikipedia."

# 2. Configure the Agent
concierge_agent = Agent(
    name="live_travel_concierge",
    model="gemini-2.5-flash-lite", 
    instruction="""
    You are a live travel assistant. 
    Your goal is to provide accurate, real-time information to travelers.
    When a user mentions a city, use your tools to find both its current weather 
    and interesting facts about the location to help them decide if they should visit.
    Summarize your findings in a friendly, conversational tone.
    """,
    description="Provides real-time weather and cultural facts about global cities.",
    tools=[get_live_weather, get_city_info],
    planner=BuiltInPlanner(
        thinking_config=types.ThinkingConfig(
            include_thoughts=True,
            thinking_budget=1024,
        )
    )
)
print(f"🧞 Agent '{concierge_agent.name}' is created and ready for adventure!")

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
session = asyncio.run(get_session(concierge_agent, session_service, my_user_id))

# 3. Putting it all together...calling the agent with query
query = "I'm thinking of visiting Denver. What's it like there and what's the weather today?"
print(f"🗣️ User Query: '{query}'")
final_response = run_agent_query(concierge_agent, session_service, session, query, my_user_id)
print(f"Final Response: \n{final_response}")