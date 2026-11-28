####### Prompt Template #######
######## Does human language to json data format #####


from dotenv import load_dotenv
load_dotenv()

from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from pydantic import BaseModel
from typing import List, Optional
from langchain_core.output_parsers import PydanticOutputParser

model = ChatOllama(model="llama3.1:8b", temperature = 0.2)

class Movie(BaseModel): ### Form
    title: str
    release_year : Optional[int]
    genre: List[str]

parser = PydanticOutputParser(pydantic_object=Movie) ### Checking if form is correct

prompt = ChatPromptTemplate.from_messages([ 
    ( "system", 
    """ You are a movie information extraction assistant. 
    Extract movie information from the paragraph {format_instructions}""" ), 
    ( "human", 
     "Extract information from the following paragraph:"
     "{paragraph}" ) ])

para = input("You paragraph :")

final_prompt = prompt.invoke({"paragraph" : para, "format_instructions" : parser.get_format_instructions()})

response = model.invoke(final_prompt)
movie_data = parser.parse(response.content)
print(response.content)
print(movie_data)