from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

docs = [
    Document(page_content="Gradient descent is optimization", metadata={"source":"AI"}),
    Document(page_content="Gradient descent is min loss", metadata={"source":"AI"}),
    Document(page_content="Gradient descent is optimization and min loss", metadata={"source":"AI"}),
    Document(page_content="support vector machines", metadata={"source":"AI"}),
]

embeddings = OllamaEmbeddings(model="nomic-embed-text")

vector_store = Chroma.from_documents(docs,embeddings) # stores temporarily on RAM as no persist permanent directory

############# Similarity ################

mmr_retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k":3}
)

print("Similarity search results")

similarity_docs = mmr_retriever.invoke("What is Gradient Descent?")

for doc in similarity_docs:
    print(doc.page_content)

################# MMR ####################

mmr_retriever = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={"k":3}
)

print("mmr search results")

mmr_docs = mmr_retriever.invoke("What is Gradient Descent?")

for doc in mmr_docs:
    print(doc.page_content)