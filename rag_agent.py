from langgraph.graph import StateGraph, END
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from typing import TypedDict
import wikipedia
from dotenv import load_dotenv
import os

load_dotenv()

# Load your RAG vector DB
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectordb = Chroma(
    persist_directory="C:/Users/HP/Downloads/Upskilling/RAGS/rag-project/chroma_db",
    embedding_function=embeddings
)

@tool
def search_document(question: str) -> str:
    """Search the uploaded PDF document for relevant information."""
    chunks = vectordb.similarity_search(question, k=3)
    if not chunks:
        return "No relevant information found in the document."
    return "\n".join([chunk.page_content for chunk in chunks])

@tool
def search_wikipedia(query: str) -> str:
    """Search Wikipedia for general knowledge about a topic."""
    try:
        return wikipedia.summary(query, sentences=3)
    except:
        return f"No Wikipedia article found for: {query}"

tools = [search_document, search_wikipedia]

llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model_name="llama-3.3-70b-versatile",
    temperature=0
).bind_tools(tools, tool_choice="auto")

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

        if tool_name == "search_document":
            result = search_document.invoke(tool_args)
        elif tool_name == "search_wikipedia":
            result = search_wikipedia.invoke(tool_args)

        print(f"🔧 {tool_name}: {str(result)[:150]}")
        results.append(f"{tool_name} result: {result}")

    return {
        "messages": state["messages"] + [HumanMessage(content="\n".join(results))],
        "iterations": state["iterations"]
    }

def should_continue(state: AgentState):
    last_message = state["messages"][-1]
    if state["iterations"] > 8:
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

result = agent.invoke({
    "messages": [HumanMessage(content="""
        Search my document and answer this question:
        What are the major landforms of the Earth described in this document?
        Also search Wikipedia to add more context about landforms.
        Give me a combined comprehensive answer.
    """)],
    "iterations": 0
})