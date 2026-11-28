#### Running 2 chains at once ######

from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel

short_prompt = ChatPromptTemplate.from_template(
    "Explain {topic} in 1-2 lines"
)

detail_prompt = ChatPromptTemplate.from_template(
    "Explain {topic} in detail"
)

model = ChatOllama(model="llama3.1:8b")

parser = StrOutputParser()

Chain = RunnableParallel({
    "short": short_prompt | model | parser,
    "detailed" : detail_prompt | model | parser
})

result = Chain.invoke({"topic":"Machine Learning"})

print(result['short'])
print(result['detailed'])