import random
import os
from google.adk.agents import Agent
from dotenv import load_dotenv

load_dotenv("c:/AISCRIPT/.env", override=True)
#C:\AIScript\.env
google_api_key = os.getenv("GOOGLE_API_KEY")

def random_number() -> dict:
    """
    Generate a random number between 1 and 100.
    """
    return {"number": random.randint(1, 100)}


def get_weather(city: str) -> dict:
    """
    Get the weather for a given city.
    """
    return {"weather": "sunny"}


root_agent = Agent(
    model="gemini-2.5-flash-lite",
    name="Traditional_Agent",
    instruction="""
    You are a helpful assistant that can help 
    with a variety of tasks.
    """,
    tools=[random_number, get_weather],
)
