# Creating Different versions of the Question

from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_classic.retrievers.multi_query import MultiQueryRetriever

docs = [
    Document(page_content="Gradient descent is optimization", metadata={"source":"AI"}),
    Document(page_content="Gradient descent is min loss", metadata={"source":"AI"}),
    Document(page_content="Gradient descent is optimization and min loss", metadata={"source":"AI"}),
    Document(page_content="support vector machines", metadata={"source":"AI"}),
]

embeddings = OllamaEmbeddings(model="nomic-embed-text")

vector_store = Chroma.from_documents(docs,embeddings) 

retriever = vector_store.as_retriever() # Similarity or MMR

llm = ChatOllama(model="llama3.1:8b")

multi_query_retriever = MultiQueryRetriever.from_llm(
    retriever=retriever,
    llm=llm
)

query = "What is Gradient Descent"

docs = multi_query_retriever.invoke(query)

for doc in docs:
    print(doc.page_content)