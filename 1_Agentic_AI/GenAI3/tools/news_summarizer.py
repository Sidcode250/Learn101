from dotenv import load_dotenv
load_dotenv()

from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

search_tool = TavilySearchResults(
    max_result=5,
)

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are helpful AI assistant"),
    ("human", "summarize these news in few bullet points, news = {news}")
    ])

model = ChatOllama(model="llama3.1:8b")

parser = StrOutputParser()

chain = prompt | model | parser

news_result = search_tool.run("Latest AI news of november 2026")

output = chain.invoke({"news": news_result})

print(output)