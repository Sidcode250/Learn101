#### giving two inputs for prompt ####

from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from langchain_core.output_parsers import StrOutputParser
from langchain_core. runnables import RunnableParallel, RunnableLambda

short_prompt = ChatPromptTemplate.from_template(
    "Explain {topic} in 1-2 lines"
)

detail_prompt = ChatPromptTemplate.from_template(
    "Explain {topic} in detail"
)

model = ChatOllama(model="llama3.1:8b")

parser = StrOutputParser()

Chain = RunnableParallel({
    "short": RunnableLambda(lambda x: x['short']) | short_prompt | model | parser,         #<<<#
    "detailed" : RunnableLambda(lambda x: x['detailed']) | detail_prompt | model | parser      #                                         #
})                                                                                             # 
                                                                                               # 
result = Chain.invoke({                                                                        #         
    "short":{"topic":"Machine Learning"},   # the runnable parallel to go into             #>>>#
    "detailed": {"topic":"Artificial Intelligence"}})

print(result['short'])
print(result['detailed'])