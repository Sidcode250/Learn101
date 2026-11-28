# Downloading Embedding Model Locally # Uses sentence transformers

from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(model_name = "sentence-transformers/all-MiniLM-L6-v2")

texts = ["Hello this is Sid", "Hello Youtube", "you are all very smart"]

vector = embeddings.embed_documents(texts)

print(vector)