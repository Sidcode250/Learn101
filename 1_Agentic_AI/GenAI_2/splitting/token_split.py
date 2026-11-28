from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import TokenTextSplitter

doc_obj = PyPDFLoader("documents/ns.pdf")

doc = doc_obj.load()

splitter = TokenTextSplitter(
    chunk_size = 500, 
    chunk_overlap = 10 
)

chunks = splitter.split_documents(doc)

print(len(chunks))