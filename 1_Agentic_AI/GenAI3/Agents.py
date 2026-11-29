from dotenv import load_dotenv
load_dotenv()

from langchain_ollama import ChatOllama
from langchain.tools import tool
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from tavily import TavilyClient

import os
import requests

from langchain_ollama import ChatOllama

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

tools = {
    "get_weather":get_weather,
    "get_news":get_news
}

llm_with_tool = llm.bind_tools([get_weather,get_news])

################### Agent LOOP ###############

messages = []

print("City intelligence System")
print("type Exit to quit")

while True:
    user_input = input("You : ")
    if user_input.lower() == "exit":
        break
    messages.append(HumanMessage(content = user_input))

    while True:
        result = llm_with_tool.invoke(messages)

        messages.append(result)

        if result.tool_calls:
            for tool_call in result.tool_calls:
                tool_name = tool_call['name']

                # Human in the loop
                confirm = input(f"Agent wants to call {tool_name} Approve (yes/no)")

                if confirm.lower() == "no":
                    print("tool call denied")
                    break

                tool_result = tools[tool_name].invoke(tool_call)

                messages.append(ToolMessage(
                    content = tool_result,
                    tool_call_id = tool_result['id']
                ))
            continue
        else:
            print(result.content)