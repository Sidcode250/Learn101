from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from langchain_core.output_parsers import StrOutputParser

prompt = ChatPromptTemplate.from_messages([
    ("system", "Explain the given topic"),
    ("human", "{topic}")
])

model = ChatOllama(model="llama3.1:8b", temperature=0.2)

parser = StrOutputParser()

runnable = prompt | model | parser

result = runnable.invoke("Machine Learning")
print(result)