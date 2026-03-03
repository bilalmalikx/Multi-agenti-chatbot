from langgraph.graph import StateGraph, START, END
from typing import Annotated, TypedDict
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.message import add_messages

load_dotenv()

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)

class ChatState(TypedDict):
    message: Annotated[list[BaseMessage], add_messages]
    route: str


# 🔹 Router Agent
def router_agent(state: ChatState):
    user_query = state["message"][-1].content

    prompt = f"""
    Classify this query as SIMPLE or COMPLEX.
    Query: {user_query}
    Only respond with one word: SIMPLE or COMPLEX
    """

    decision = llm.invoke([HumanMessage(content=prompt)])
    route = decision.content.strip().upper()

    return {
        "route": route,
        "message": [AIMessage(content=f"[Router Decision]: {route}")]
    }


# 🔹 Research Agent
def research_agent(state: ChatState):
    messages = state["message"]
    response = llm.invoke(messages)

    return {
        "message": [AIMessage(content=f"[Research Agent]:\n{response.content}")]
    }


# 🔹 Critic Agent (only for complex)
def critic_agent(state: ChatState):
    last_answer = state["message"][-1].content

    prompt = f"""
    Improve and refine the following answer professionally:

    {last_answer}
    """

    improved = llm.invoke([HumanMessage(content=prompt)])

    return {
        "message": [AIMessage(content=f"[Critic Agent Improved]:\n{improved.content}")]
    }


# 🔹 Conditional Routing
def route_decision(state: ChatState):
    if state["route"] == "COMPLEX":
        return "critic"
    return END


# Graph Build
checkpointer = InMemorySaver()
graph = StateGraph(ChatState)

graph.add_node("router", router_agent)
graph.add_node("research", research_agent)
graph.add_node("critic", critic_agent)

graph.add_edge(START, "router")
graph.add_edge("router", "research")
graph.add_conditional_edges("research", route_decision)
graph.add_edge("critic", END)

workflow = graph.compile(checkpointer=checkpointer)