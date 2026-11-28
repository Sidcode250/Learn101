from langchain_community.document_loaders import WebBaseLoader

url = "https://en.wikipedia.org/wiki/Artificial_intelligence?utm_source=chatgpt.com"

data_obj = WebBaseLoader(url)

data = data_obj.load()

print(data)