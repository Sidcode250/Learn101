from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

doc_obj = PyPDFLoader("documents/ns.pdf")

doc = doc_obj.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size = 500, # first it searches for /n or /n/n or " " something and adds to current chunk till limit is reached, then it creats new chunk
    chunk_overlap = 10 # how are   you doing # tot_chr = 19, how are = 7, you doing = 9, if chunk limit is 8 it will create 2 chunks(7,8(you doin)) if chunk limit is 20 it will create one chunk
)

chunks = splitter.split_documents(doc)

print(len(chunks))