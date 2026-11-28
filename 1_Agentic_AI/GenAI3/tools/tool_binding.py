from langchain_ollama import ChatOllama
from langchain.tools import tool
from rich import print

#creating a tool

@tool
def len_txt(text:str) -> int:
    '''Gives length of the text'''
    return len(text)

llm = ChatOllama(model="llama3.1:8b")  # This is a simple llm
llm_with_tool = llm.bind_tools([len_txt])  # this is llm with tools, it will provide information to llm which tools will give, will use more tokens

result = llm.invoke("Hello")
result2 = llm_with_tool.invoke("Return number of characters in this text : 'Hello how are you'")

print(result2)