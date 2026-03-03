# for the MCP github agent to work, ensure that Nodejs is installed. npx is used to connect using MCP
import os
from google.adk.agents import LlmAgent
from google.adk.tools.mcp_tool import MCPToolset
from google.adk.tools.mcp_tool.mcp_session_manager import StdioConnectionParams
# import google.generativeai as genai
# from google import genai
from mcp import StdioServerParameters
from dotenv import load_dotenv

# 1. Configuration
load_dotenv("c:/AISCRIPT/.env", override=True)
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
# genai.configure(api_key=GOOGLE_API_KEY)
GITHUB_TOKEN = os.getenv("GITHUB_PERSONAL_ACCESS_TOKEN")

# 2. Define the Agent
github_assistant = LlmAgent(
    model='gemini-2.5-flash-lite',
    name='github_expert',
    instruction='You are an assistant that helps manage GitHub repositories. Use the provided tools to search code or create issues.',
    tools=[
        MCPToolset(
            connection_params=StdioConnectionParams(
                server_params=StdioServerParameters(
                    command='npx',
                    args=[
                        "-y",
                        "@modelcontextprotocol/server-github@latest"
                    ],
                    env={
                        "GITHUB_PERSONAL_ACCESS_TOKEN": GITHUB_TOKEN
                    }
                )
            )
        )
    ]
)

# 3. For running via the ADK Web UI, export the agent
# Note: In ADK, root_agent is the default entry point for 'adk web'
root_agent = github_assistant


# Start the UI:
# go to the parent directory of the directory github_agent.py is in, then run:
# adk web

# Interact: 
# Open http://localhost:8000 in a browser. Select the github_agent and try a prompt like:
# "List the top 5 issues by created date, in the repository google/adk-python."
# "Search for 'MCPToolset' in the google/adk-python repository." 

# Key Implementation Details
# MCPToolset: Handles the "handshake" where the MCP server provides available tools (like create_issue, search_code) to the ADK agent.
# StdioConnectionParams: Configures how the agent launches the MCP server. This uses npx to fetch and run the official GitHub MCP server on demand.
# Dynamic Tooling: The agent discovers capabilities dynamically from the MCP server schema