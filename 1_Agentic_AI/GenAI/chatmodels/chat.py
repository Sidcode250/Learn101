from dotenv import load_dotenv

load_dotenv()

from langchain_ollama import ChatOllama

model = ChatOllama(model="llama3.1:8b", temperature=0, max_tokens = 50) # temperature = creativity

response = model.invoke("What is RAG")

print(response.content)