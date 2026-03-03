import asyncio
from google.adk.runners import Runner
from google.adk.agents import Agent
from google.adk.sessions import InMemorySessionService, Session
from google.genai.types import Content, Part




# 3. Utility function to run the query against the agent
def run_agent_query(agent: Agent, session_service: InMemorySessionService, session: Session, query: str, user_id: str):
    # --- Initialize our Session Service ---

    runner = Runner(
        agent=agent,
        session_service=session_service,
        app_name=agent.name
    )
    print(f"\n🚀 Running query for agent: '{agent.name}' in session: '{session.id}'...")

    new_message = Content(parts=[Part(text=query)], role="user")
    final_response = ""
    try:
        events = runner.run(user_id=user_id, session_id=session.id, new_message=new_message)
        for event in events:
            # print(f"EVENT: {event}")
            if event.content and event.content.parts:
                for part in event.content.parts:
                    # v1.23 uses 'thought' attribute on Part objects
                    if getattr(part, 'thought', False):
                        print(f"  [Thought]: {part.text[:75]}...")

            calls = event.get_function_calls()
            if calls:
                for call in calls:
                    # call.name and call.args are used in v1.23
                    print(f"  [Action]: Calling {call.name}({call.args})")
                    
            if event.is_final_response():
                final_response = event.content.parts[0].text if event.content.parts else "No response generated."
                print(f"\n[Travel Concierge]:\n{final_response}")
    except Exception as e:
        final_response = f"An error occurred: {e}"

    print("\n" + "-"*50)
    print("✅ Final Response:")
    # display(Markdown(final_response))
    print(final_response)
    print("-"*50 + "\n")
    return final_response