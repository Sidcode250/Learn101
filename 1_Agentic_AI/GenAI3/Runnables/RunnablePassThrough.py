from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough

code_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a code generator"),
    ("human", "generate code for the following : {topic}")
])

explaination_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a code explainer"),
    ("human", "explain this code : {code}")
])

model = ChatOllama(model="llama3.1:8b", temperature=0.2)

parser = StrOutputParser()

seq = code_prompt | model | parser  ##### sequence -----
                                    
seq2 = RunnableParallel({                                #    code (runnablepassthroung)
    "code" : RunnablePassthrough(),               ######## --<
    "explanation" : explaination_prompt | model | parser #    explanation (another seq)
})

chain = seq | seq2   #   -----<

result = chain.invoke({"topic":"Python code for palindrome"})

print(result['code'])
print(result['explanation'])