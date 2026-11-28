from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate

llm_model = ChatOllama(model="llama3.1:8b", temperature=0.2)

embedding_model = OllamaEmbeddings(model="nomic-embed-text")


########################## Took the available data created in main_db ###################
vectorstore = Chroma( 
    persist_directory="pro_db",
    embedding_function=embedding_model
)

#################################### Retrieved the Data #################################
retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs = {
        "k":4,
        "fetch_k":10, # Top 10 results from similarity search
        "lambda_mult": 0.5 # How diverse answers
    }
)

#################################### Created the prompt ###################################
prompt = ChatPromptTemplate.from_messages([
    ("system", """Use only provided context to answer the question"""),
    ("human", """Context : {context}, Question : {question}""")
])


##################################### Creating the App ####################################
print("RAG system created")

print("press 0 to exit")

while True:
    query = input("You : ") ########### Taking input ###########
    if query == "0":
        break

    docs = retriever.invoke(query) ######## retrieving docs from the query #######

    context = "".join(
        [doc.page_content for doc in docs] ####### creating context using page content from given doc
    )

    final_prompt = prompt.invoke({  ####### Starting prompt and giving the input in prompt after retrieving results from query
        "context" : context,
        "question" : query
    })

    response = llm_model.invoke(final_prompt)

    print(f" AI : {response.content}")