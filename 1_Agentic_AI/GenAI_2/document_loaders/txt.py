from langchain_ollama import ChatOllama
from langchain_community.document_loaders import TextLoader
from langchain_core.prompts import ChatPromptTemplate

data = TextLoader("documents/ns_support_kb.txt") # creates data's object in memory
docs = data.load() # opens that object # can be many docs [(), (), ()] # all have metadata and page_content, (metadata={}, page_content="")

template = ChatPromptTemplate.from_messages(
    [("system", "You are a AI that summarizes text"),
     ("human", "{data}")]
)

prompt = template.format_messages(data = docs[0].page_content) # first docs page content

model = ChatOllama(model="llama3.1:8b", temperature=0)

response = model.invoke(prompt)

print(response.content)