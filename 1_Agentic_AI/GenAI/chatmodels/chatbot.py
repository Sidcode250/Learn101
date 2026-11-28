from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

from langchain_ollama import ChatOllama
from langchain_core.messages import AIMessage, SystemMessage, HumanMessage

app = FastAPI()
model = ChatOllama(model="llama3.1:8b", temperature=0.5)

# Global state to hold messages (matches your script's behavior)
messages = []

class ModeRequest(BaseModel):
    choice: int

class ChatRequest(BaseModel):
    prompt: str

@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    with open("htmlchatbot.html", "r") as f:
        return f.read()

@app.post("/set_mode")
async def set_mode(request: ModeRequest):
    global messages
    
    if request.choice == 1:
        mode = "You are angry"
    elif request.choice == 2:
        mode = "You are sad"
    elif request.choice == 3:
        mode = "You are funny"
    else:
        raise HTTPException(status_code=400, detail="Invalid choice")

    messages = [SystemMessage(content=mode)]
    return {"status": "success"}

@app.post("/chat")
async def chat(request: ChatRequest):
    global messages
    
    if not messages:
        raise HTTPException(status_code=400, detail="Initialize mode first")

    messages.append(HumanMessage(content=request.prompt))
    
    if request.prompt == "0":
        # Mimics the "break" and "print(messages)" from your script
        print(messages)
        messages = [] # Reset for next run
        return {"response": "Session ended. Messages printed to server console."}

    response = model.invoke(messages)
    messages.append(AIMessage(content=response.content))
    
    return {"response": response.content}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)