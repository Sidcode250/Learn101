from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter

doc_obj = TextLoader('documents/ns_support_kb.txt')
doc = doc_obj.load()

splitter = CharacterTextSplitter(
    separator="", #if you remove this, the chunk_size and all wont matter, it will create new chunk after every bullet point in text doc
    chunk_size = 100,
    chunk_overlap = 1
)

chunks = splitter.split_documents(doc)

for i in chunks:
    print(i.page_content)
    print("")
    print("")
    print("")