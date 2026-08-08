from langgraph.graph import StateGraph, END
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from typing import TypedDict, Annotated
import operator
from dotenv import load_dotenv
import os

load_dotenv()

# Define tools
@tool
def calculate(expression: str) -> str:
    """Calculate a mathematical expression. Input should be a math expression like '2 + 2' or '10 * 5'."""
    try:
        result = eval(expression)
        return f"Result: {result}"
    except:
        return "Invalid expression"

@tool
def classify_text(text: str) -> str:
    """Classify text as positive, negative, or neutral sentiment."""
    positive_words = ["good", "great", "excellent", "amazing", "love"]
    negative_words = ["bad", "terrible", "awful", "hate", "poor"]
    
    text_lower = text.lower()
    if any(word in text_lower for word in positive_words):
        return "positive"
    elif any(word in text_lower for word in negative_words):
        return "negative"
    else:
        return "neutral"

tools = [calculate, classify_text]

# Bind tools to LLM
llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model_name="llama-3.3-70b-versatile"
).bind_tools(tools)

class AgentState(TypedDict):
    messages: list

def agent_node(state: AgentState):
    response = llm.invoke(state["messages"])
    return {"messages": state["messages"] + [response]}

def tool_node(state: AgentState):
    last_message = state["messages"][-1]
    tool_results = []
    
    for tool_call in last_message.tool_calls:
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]
        
        if tool_name == "calculate":
            result = calculate.invoke(tool_args["expression"])
        elif tool_name == "classify_text":
            result = classify_text.invoke(tool_args["text"])
        
        print(f"🔧 Tool used: {tool_name} → {result}")
        tool_results.append(result)
    
    return {"messages": state["messages"] + [HumanMessage(content=str(tool_results))]}

def should_use_tool(state: AgentState):
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "use_tool"
    return END

# Build graph
graph = StateGraph(AgentState)
graph.add_node("agent", agent_node)
graph.add_node("tool", tool_node)
graph.set_entry_point("agent")
graph.add_conditional_edges("agent", should_use_tool, {
    "use_tool": "tool",
    END: END
})
graph.add_edge("tool", "agent")

agent = graph.compile()

# Test
result = agent.invoke({
    "messages": [HumanMessage(content="Calculate 25 * 48 and also classify this text as positive or negative: 'This product is amazing!'")]
})

print("\nFinal messages:")
for msg in result["messages"]:
    print(f"  {type(msg).__name__}: {msg.content[:100] if msg.content else '[tool call]'}")