from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

from langchain_core.documents import Document

docs = [
    Document(page_content="Python in Artificial Intelligence", metadata={"source":"Python"}),
    Document(page_content="Pandas in Artificial Intelligence", metadata={"source":"Pands"})
]

embedding_model = OllamaEmbeddings(model="nomic-embed-text")

vectorstore = Chroma.from_documents(
    documents=docs,
    embedding=embedding_model,
    persist_directory="chroma-db"
)

result = vectorstore.similarity_search("Pandas", k=1)

print(result[0].page_content)

retriever = vectorstore.as_retriever()

docs = retriever.invoke("Pandas")

print(docs[0].page_content)