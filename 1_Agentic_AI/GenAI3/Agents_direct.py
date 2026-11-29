from dotenv import load_dotenv
load_dotenv()

from langchain_ollama import ChatOllama
from langchain.tools import tool
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from tavily import TavilyClient

import os
import requests

from rich import print

from langchain_ollama import ChatOllama

from langchain.agents import create_agent

from langchain.agents.middleware import wrap_tool_call

################## Weather Tool ###################

@tool
def get_weather(city: str) -> str:
    """Get current Weather"""
    api_key = os.getenv("OPENWEATHER_API_KEY")

    url = f"http://api.openweathermap.org/data/2.5/weather?q={city},IN&appid={api_key}&units=metric"

    response = requests.get(url)
    data = response.json()

    if str(data.get("cod")) != "200":
        return "Error retrieving weather"

    temperature = data["main"]["temp"]
    weather_description = data["weather"][0]["description"]

    return f"Weather in {city}: {weather_description}, {temperature}°C"

################### News Tool #######################

@tool
def get_news(city:str) -> str:
    """Get latest news about a city"""

    tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KET"))

    response = tavily_client.search(
        query=f"latest news in {city}",
        search_depth="basic",
        max_results=3
    )

    results = response.get("results", [])

    if not results:
        return f"No news found for {city}"

    news_list = []

    for r in results:
        title = r.get("title", "No title")
        url = r.get("url", "")
        snippet = r.get("content", "")

        news_list.append(
            f"- {title}\n {url}\n {snippet}"
        )

    return f"Latest news in {city}:\n\n" + "\n\n".join(news_list)

################## LLM Build ##################

llm = ChatOllama(model="llama3.1:8b")

################# Middle Ware #################

@wrap_tool_call
def human_approval(request, handler):
    """Ask for Human Approval before every tool call"""
    tool_name = request.tool_call["name"]            # get the tool name of which tool is agent using, binded while creating agent
    confirm = input(f"Agent wants to call {tool_name}. Approve? (yes/no) : ")

    if confirm.lower() == "no":
        return ToolMessage(
            content="Tool Call denied by user.",
            tool_call_id=request.tool_call['id']
        )

    return handler(request)

################# Agent Build #################

agent = create_agent(
    llm,
    tools = [get_weather, get_news],
    system_prompt="you are a helpful city assistant"
)

print("City Agent | type exit to quit")

while True:
    user_input = input("You : ")
    if user_input.lower() == "exit":
        break
    result = agent.invoke({
        "messages":[{"role":"user", "content":user_input}]
    })

    print("bot : ",result['messages'][-1].content)