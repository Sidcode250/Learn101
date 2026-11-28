from langchain_ollama import ChatOllama
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate

model = ChatOllama(model="llama3.1:8b", temperature=0)

doc_obj = PyPDFLoader("documents/ns.pdf")
docs = doc_obj.load()

template = ChatPromptTemplate([
    ("system","Summarize this pdf"),
    ("human", "{data}")
])

prompt = template.format_messages(data = docs)
response = model.invoke(prompt)

print(response.content)