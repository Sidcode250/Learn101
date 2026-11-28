######## Creating a tool ########

from langchain.tools import tool

@tool
def get_greeting(name : str) -> str:
    """Generate a greeting message"""
    return f"Hello {name}"

result = get_greeting.invoke({"name":"Siddharth"})
print(result)

print(get_greeting.name)
print(get_greeting.description)
print(get_greeting.args)