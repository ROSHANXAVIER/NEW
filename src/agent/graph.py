import os
from typing import TypedDict, Literal
from dotenv import load_dotenv

from langgraph.graph import StateGraph, END
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# 1. Load Environment Variables (Reads your .env file)
#    This ensures GOOGLE_API_KEY is available
load_dotenv()

# 2. Define the State
#    (In a complex app, this might move to a state.py file later)
class ResumeState(TypedDict):
    resume_text: str
    classification: str  # 'APPROVE' or 'REJECT'
    feedback: str

# 3. Initialize the Model
#    We do this globally so nodes can access it
if not os.environ.get("GOOGLE_API_KEY"):
    raise ValueError("GOOGLE_API_KEY not found in .env file")

llm = ChatGoogleGenerativeAI(model="gemini-pro", temperature=0)

# 4. Define the Nodes
def classifier_agent(state: ResumeState):
    """The Brain: Decides if the resume is good or bad."""
    print(f"\n--- Classifying Resume: {state['resume_text'][:30]}... ---")
    
    template = """You are an expert technical recruiter. Analyze the following resume summary.
    If the candidate has experience with 'Python' and 'AI', output exactly: APPROVE.
    Otherwise, output exactly: REJECT.
    
    Resume: {resume}
    
    Decision:"""
    
    prompt = ChatPromptTemplate.from_template(template)
    chain = prompt | llm | StrOutputParser()
    
    decision = chain.invoke({"resume": state["resume_text"]}).strip()
    return {"classification": decision}

def hr_queue_node(state: ResumeState):
    print("✅ STATUS: Sent to Human Resources.")
    return {"feedback": "HR notified."}

def auto_reject_node(state: ResumeState):
    print("❌ STATUS: Sent rejection email.")
    return {"feedback": "Rejected."}

# 5. Define Conditional Logic
def decide_next_node(state: ResumeState) -> Literal["hr", "reject"]:
    if state["classification"] == "APPROVE":
        return "hr"
    return "reject"

# 6. Build the Graph
builder = StateGraph(ResumeState)

builder.add_node("classifier", classifier_agent)
builder.add_node("hr", hr_queue_node)
builder.add_node("reject", auto_reject_node)

builder.set_entry_point("classifier")

builder.add_conditional_edges(
    "classifier", 
    decide_next_node, 
    {"hr": "hr", "reject": "reject"}
)

builder.add_edge("hr", END)
builder.add_edge("reject", END)

# 7. EXPORT THE GRAPH
#    This is the most important line for this template structure.
#    Variables named 'graph' or 'app' are automatically picked up by LangGraph tools.
graph = builder.compile()

# 8. Local Testing Block
#    This allows you to run "python src/agent/graph.py" to test it immediately.
if __name__ == "__main__":
    print("Running local test...")
    
    # Test 1: Good
    dummy_resume = "Senior Python Developer with 5 years of AI experience."
    result = graph.invoke({"resume_text": dummy_resume})
    print(f"Result: {result['feedback']}")
    
    print("-" * 20)
    
    # Test 2: Bad
    bad_resume = "Chef with 5 years of cooking experience."
    result = graph.invoke({"resume_text": bad_resume})
    print(f"Result: {result['feedback']}")
