################# Loading File #################
from langchain_community.document_loaders import PyPDFLoader
docs_obj = PyPDFLoader("GenAI_2/documents/ns.pdf")
docs = docs_obj.load()

################### Chunks #####################
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size = 500,
    chunk_overlap = 10
)

chunks = splitter.split_documents(docs)

################# Embedding ####################
from langchain_ollama import OllamaEmbeddings

embedding_model = OllamaEmbeddings(model="nomic-embed-text")

############### Storing in db ##################

from langchain_chroma import Chroma

vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    persist_directory="pro_db"
)