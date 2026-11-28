
import streamlit as st

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate


# ########################## Page Configuration ##########################

st.set_page_config(
    page_title="RAG Application",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 RAG Application")
st.write("Ask questions based on the provided PDF document.")


# ########################## Initialize Models ##########################

llm_model = ChatOllama(
    model="llama3.1:8b",
    temperature=0.2
)

embedding_model = OllamaEmbeddings(
    model="nomic-embed-text"
)


# ########################## Load Vector Database ##########################

vectorstore = Chroma(
    persist_directory="pro_db",
    embedding_function=embedding_model
)


# ########################## Create Retriever ##########################

retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 4,
        "fetch_k": 10,
        "lambda_mult": 0.5
    }
)


# ########################## Create Prompt ##########################

prompt = ChatPromptTemplate.from_messages([
    ("system", "Use only provided context to answer the question"),
    ("human", "Context: {context}, Question: {question}")
])


# ########################## User Input ##########################

query = st.text_input("Enter your question:")

if st.button("Submit"):

    if query:

        # Retrieve relevant documents
        docs = retriever.invoke(query)

        # Create context
        context = "".join(
            [doc.page_content for doc in docs]
        )

        # Generate prompt
        final_prompt = prompt.invoke({
            "context": context,
            "question": query
        })

        # Generate response
        response = llm_model.invoke(final_prompt)

        # Display response
        st.subheader("AI Response")
        st.write(response.content)

    else:
        st.warning("Please enter a question.")
