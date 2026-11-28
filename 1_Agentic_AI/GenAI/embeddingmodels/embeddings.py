from dotenv import load_dotenv
from langchain_ollama import OllamaEmbeddings

load_dotenv()

embeddings = OllamaEmbeddings(model="nomic-embed-text:latest", dimensions=64)

texts = ["Hello this is Sid", "Hello Youtube", "you are all very smart"]

vector = embeddings.embed_documents(texts)

print(vector)