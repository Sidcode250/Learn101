import os

############# Creating State ##############

from typing import TypedDict

class pipelinestate(TypedDict):
    raw_input : str
    edited_text : str
    script_text : str
    final_output : str

########### Creting nodes ##############

from langchain_ollama import ChatOllama

llm = ChatOllama(model="llama3.1:8b", temperature=0.7)



def editor_node(state: pipelinestate) -> dict:
    """Stage 1: Cleans up grammer, removes typos, and refines the tone."""
    print("\n--- [Stage 1] Executing Editor Node ---")

    prompt = (
        "You are and expert copywriter. Clean up the following raw text."
        "Fix any grammatical errors, spelling mistakes, and smooth out the transition flow"
        "while keeping the core message intact. Return only the edited text.\n\n"
        f"Text: \n{state['raw_input']}"
    )

    response = llm.invoke(prompt)

    return {"edited_text" : response.content.strip()}



def scriptwriter_node(state: pipelinestate) -> dict:
    """Stage 2: Formats the clean text into an engaging video script style."""
    print("\n--- [Stage 2] Executing Scriptwriter Node ---")

    prompt = (
        "You are a charismatic youtube content creater. Take this edited text and transform"
        "it into a highly engaging, punchy, conversational video script hook. Make it sound"
        "like a real person speaking passionately. Retrun only the script conent.\n\n"
        f"Edited Text: \n{state['edited_text']}"
    )

    response = llm.invoke(prompt)

    return {"script_text" : response.content.strip()}



def translator_node(state: pipelinestate) -> dict:
    """Stage 3: Translates the script into natural flowing Hinglish"""
    print("\n--- [Stage 3] Executing Hinglish Translator Node ---")

    prompt = (
        "You are and expert content localizer for the Indian market. Take the following script"
        "and convert it into natural, flowing 'Hinglish'. Do not simply translate it sentence-by-sentence"
        "Alternate comfortably between Hindi and English\n\n"
        f"Script: \n{state['script_text']}"
    )

    response = llm.invoke(prompt)

    return {"final_output" : response.content.strip()}

############## Creating Graph ##################

from langgraph.graph import StateGraph, START, END

#create the graph
graph = StateGraph(pipelinestate)

#add nodes
graph.add_node("editor", editor_node)
graph.add_node("scriptwriter", scriptwriter_node)
graph.add_node("translator", translator_node)

#add edges
graph.add_edge(START, "editor")
graph.add_edge("editor", "scriptwriter")
graph.add_edge("scriptwriter", "translator")
graph.add_edge("translator", END)

#compile
app = graph.compile()

result = app.invoke({
    "raw_input" : "AI agents are the future of tech."
})

#print result
print("result : ")
print(result['final_output'])