"""Daily Briefing Agent with MCP Tools."""
# Imports
import sys
import os

root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(root_dir)

from dotenv import load_dotenv
load_dotenv()

from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain.messages import HumanMessage, AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from langchain_mcp_adapters.client import MultiServerMCPClient
import asyncio
from scripts import utils, base_tools, prompts

import time, random

# Set UTF-8 encoding for Windows console
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(root_dir)

load_dotenv()

model = ChatOpenAI(
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
    model="gpt-5-nano"
)

checkpointer = InMemorySaver()

async def get_tools():
    mcp_config = utils.load_mcp_config("gmail", "yahoo-finance")
    # print("mcp config loaded:", mcp_config)

    client = MultiServerMCPClient(mcp_config)

    mcp_tools = await client.get_tools()

    tools = mcp_tools + [base_tools.web_search, base_tools.get_weather]

    filter_tools = ['delete_email', 'batch_modify_emails', 'batch_delete_emails','delete_label','delete_filter']
    
    safe_tools = [tool for tool in tools if tool.name not in filter_tools]

    print(f"Loaded {len(safe_tools)} Tools")
    #print(f"Tools Available\n{[tool.name for tool in safe_tools]}")

async def get_briefing(query="", thread_id='default'):
    tools = await get_tools()

    system_prompt = prompts.get_daily_briefing_prompt()

    agent = create_agent(
        model=model,
        tools=tools,
        system_prompt=system_prompt,
        checkpointer=checkpointer
    )

    if query == "":
        query = """Give me my daily briefing.
                    1. Today's weather
                    2. Today's stock news.
                    3. Summary of my recent emails.
                    4. Current top news headlines.
                    5. Current top sports headlines, preferably baseball or cricket."""
    
    config = {"configurable": {"thread_id": thread_id}}
    text = "\n============== Output =============\n"
    result = await agent.ainvoke({'messages': [HumanMessage(query)]}, config=config)
    
    response = str(text + result['messages'][-1].text)
    for character in response:
        print(character, end="", flush=True)
        num = random.uniform(0.03, 0.0125)
        time.sleep(num)
    print("\n\n")

async def ask():
    print("Chat mode has begun.\nAsk questions about:\n    Gmail,\n    yahoo finance,\n    current events.")
    while True:
        #print("\n\n\nAsk Question. Type 'q' or 'quite' to exit.")
        query = input("You: ").strip()

        if query.lower() in ["q", "quite"]:
            print("Exiting chat mode.")
            break

        await get_briefing(query)

if __name__ == "__main__":
    asyncio.run(ask())