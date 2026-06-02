from langgraph.graph import StateGraph, END
from langchain_anthropic import ChatAnthropic
from typing import TypedDict
from dotenv import load_dotenv

load_dotenv()

# ── State ──────────────────────────────────────────
class AgentState(TypedDict):
    question: str
    research: str
    analysis: str
    report: str

# ── LLM ────────────────────────────────────────────
llm = ChatAnthropic(
    model="claude-sonnet-4-20250514",
    api_key=""
)

# ── Node 1: Researcher ─────────────────────────────
def researcher(state: AgentState) -> AgentState:
    print("🔍 Researcher agent working...")
    response = llm.invoke(
        f"Research this business question thoroughly: {state['question']}"
    )
    return {"research": response.content}

# ── Node 2: Analyst ────────────────────────────────
def analyst(state: AgentState) -> AgentState:
    print("📊 Analyst agent working...")
    response = llm.invoke(
        f"Based on this research: {state['research']}\n\n"
        f"Provide a structured business analysis with key insights."
    )
    return {"analysis": response.content}

# ── Node 3: Report Writer ──────────────────────────
def report_writer(state: AgentState) -> AgentState:
    print("📝 Report writer agent working...")
    response = llm.invoke(
        f"Write a clean executive report based on:\n"
        f"Question: {state['question']}\n"
        f"Analysis: {state['analysis']}"
    )
    return {"report": response.content}

# ── Build the Graph ────────────────────────────────
graph = StateGraph(AgentState)

graph.add_node("researcher", researcher)
graph.add_node("analyst", analyst)
graph.add_node("report_writer", report_writer)

graph.set_entry_point("researcher")
graph.add_edge("researcher", "analyst")
graph.add_edge("analyst", "report_writer")
graph.add_edge("report_writer", END)

agent = graph.compile()

# ── Run ────────────────────────────────────────────
if __name__ == "__main__":
    question = "What are the biggest AI trends impacting financial services in 2026?"
    print(f"\n🚀 Running agent for: {question}\n")
    
    result = agent.invoke({"question": question})
    
    print("\n" + "="*50)
    print("📋 FINAL REPORT")
    print("="*50)
    print(result["report"])