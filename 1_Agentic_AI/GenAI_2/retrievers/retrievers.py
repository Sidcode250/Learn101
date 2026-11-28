from langchain_community.retrievers import ArxivRetriever

retriver = ArxivRetriever(
    load_max_docs=3,
    load_all_available_meta=True
)

docs = retriver.invoke("Large language models")

for i, doc in enumerate(docs):
    print(f"Result {i+1}")
    print("Authors:", doc.metadata.get("Authors"))
    print("Summary:", doc.page_content[:500])