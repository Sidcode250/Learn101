from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

doc_obj = PyPDFLoader("documents/ns.pdf") # creates data's object in memory
docs = doc_obj.load() # opens that object # can be many docs [(), (), ()] # all have metadata and page_content, (metadata={}, page_content="")

splitter = RecursiveCharacterTextSplitter(
    chunk_size = 500,
    chunk_overlap = 10
)

chunks = splitter.split_documents(docs)

template = ChatPromptTemplate.from_messages(
    [("system", "You are a AI that summarizes text"),
     ("human", "{data}")]
)

prompt = template.format_messages(data = docs[0].page_content) # first docs page content

model = ChatOllama(model="llama3.1:8b", temperature=0)

response = model.invoke(prompt)

print(response.content)