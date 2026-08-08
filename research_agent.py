from langgraph.graph import StateGraph, END
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from typing import TypedDict
import wikipedia
from dotenv import load_dotenv
import os

load_dotenv()

@tool
def search_wikipedia(query: str) -> str:
    """Search Wikipedia for information about a topic."""
    try:
        result = wikipedia.summary(query, sentences=3)
        return result
    except:
        return f"No Wikipedia article found for: {query}"

@tool
def save_to_file(content: str, filename: str) -> str:
    """Save content to a text file."""
    with open(filename, "w") as f:
        f.write(content)
    return f"Saved to {filename}"

tools = [search_wikipedia, save_to_file]

llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model_name="llama-3.3-70b-versatile"
).bind_tools(tools)

class AgentState(TypedDict):
    messages: list
    iterations: int

def agent_node(state: AgentState):
    response = llm.invoke(state["messages"])
    print(f"🤖 Agent: {response.content[:150] if response.content else 'Using tool...'}")
    return {
        "messages": state["messages"] + [response],
        "iterations": state["iterations"] + 1
    }

def tool_node(state: AgentState):
    last_message = state["messages"][-1]
    results = []

    for tool_call in last_message.tool_calls:
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]

        if tool_name == "search_wikipedia":
            result = search_wikipedia.invoke(tool_args)
        elif tool_name == "save_to_file":
            result = save_to_file.invoke(tool_args)

        print(f"🔧 {tool_name}: {str(result)[:100]}")
        results.append(f"{tool_name} result: {result}")

    return {
        "messages": state["messages"] + [HumanMessage(content="\n".join(results))],
        "iterations": state["iterations"]
    }

def should_continue(state: AgentState):
    last_message = state["messages"][-1]
    if state["iterations"] > 6:
        return END
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "use_tool"
    return END

graph = StateGraph(AgentState)
graph.add_node("agent", agent_node)
graph.add_node("tool", tool_node)
graph.set_entry_point("agent")
graph.add_conditional_edges("agent", should_continue, {
    "use_tool": "tool",
    END: END
})
graph.add_edge("tool", "agent")

agent = graph.compile()

# Run it
result = agent.invoke({
    "messages": [HumanMessage(content="""
        Research these 3 topics on Wikipedia and save a summary to research_results.txt:
        1. LangChain
        2. Vector database  
        3. Retrieval Augmented Generation
        
        After researching all 3, save a combined summary to research_results.txt
    """)],
    "iterations": 0
})

print("\n✅ Research complete! Check research_results.txt")