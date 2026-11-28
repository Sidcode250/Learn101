from dotenv import load_dotenv
load_dotenv()

import streamlit as st
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

model = ChatOllama(model="llama3.1:8b", temperature=0.2)

prompt = ChatPromptTemplate.from_messages([
    ("system",
     """ You are a movie information extraction assistant. 
    Extract the following information from the provided paragraph: 
    1. Movie Name 2. Release Year 3. IMDb Rating 4. Genre 5. Director 6. Main Cast 7. Plot Summary If any information is missing, 
    write "Not mentioned". Do not invent information. At the end, provide a short summary of the movie. """),
    ("human",
     "Extract information from the following paragraph:"
     "{paragraph}")
])

st.title("Movie Information Extractor")

para = st.text_area("Your paragraph:", height=200)

if st.button("Extract"):
    final_prompt = prompt.invoke({"paragraph": para})
    response = model.invoke(final_prompt)
    st.write(response.content)