"""
LangGraph Workflow Definition for Multi-Agent Insurance Support System
"""

from typing import TypedDict, List, Annotated, Dict, Any, Optional
from langgraph.graph import StateGraph, END, add_messages

from agents import (
    supervisor_agent,
    policy_agent_node,
    billing_agent_node,
    claims_agent_node,
    general_help_agent_node,
    human_escalation_node,
    final_answer_agent
)


class GraphState(TypedDict):
    # Core conversation tracking
    messages: Annotated[List[Any], add_messages]
    user_input: str
    conversation_history: Optional[str]

    n_iteration: Optional[int]

    # Extracted context & metadata
    user_intent: Optional[str]            # e.g., "query_policy", "billing_issue"
    customer_id: Optional[str]
    policy_number: Optional[str]
    claim_id: Optional[str]
    
    # Supervisor / routing layer
    next_agent: Optional[str]             # e.g., "policy_agent", "claims_agent", etc.
    task: Optional[str]                   # Current task determined by supervisor
    justification: Optional[str]          # Supervisor reasoning/explanation
    end_conversation: Optional[bool]      # Flag for graceful conversation termination
    
    # Entity extraction and DB lookups
    extracted_entities: Dict[str, Any]    # Parsed from user input (dates, names, etc.)
    database_lookup_result: Dict[str, Any]
    
    # Escalation state
    requires_human_escalation: bool
    escalation_reason: Optional[str]
    escalate_to_human: Optional[bool]
    
    # Clarification state
    needs_clarification: Optional[bool]
    clarification_question: Optional[str]
    user_clarification: Optional[str]
    
    # Billing-specific fields
    billing_amount: Optional[float]
    payment_method: Optional[str]
    billing_frequency: Optional[str]      # "monthly", "quarterly", "annual"
    invoice_date: Optional[str]
    
    # System-level metadata
    timestamp: Optional[str]     # Track time of latest user message or state update
    final_answer: Optional[str]
    retrieved_faqs: Optional[Any]


def decide_next_agent(state):
    """Conditional routing function to determine next agent"""
    # Handle clarification case first
    if state.get("needs_clarification"):
        return "supervisor_agent"  # Return to supervisor to process the clarification
    
    if state.get("end_conversation"):
        return "end"
    
    if state.get("requires_human_escalation") or state.get("escalate_to_human"):
        return "human_escalation_agent"
    
    return state.get("next_agent", "general_help_agent")


# Create the workflow graph
workflow = StateGraph(GraphState)

# Add all agent nodes
workflow.add_node("supervisor_agent", supervisor_agent)
workflow.add_node("policy_agent", policy_agent_node)
workflow.add_node("billing_agent", billing_agent_node)
workflow.add_node("claims_agent", claims_agent_node)
workflow.add_node("general_help_agent", general_help_agent_node)
workflow.add_node("human_escalation_agent", human_escalation_node)
workflow.add_node("final_answer_agent", final_answer_agent)

# Set entry point
workflow.set_entry_point("supervisor_agent")

# Add conditional edges from supervisor
workflow.add_conditional_edges(
    "supervisor_agent",
    decide_next_agent,
    {
        "supervisor_agent": "supervisor_agent",
        "policy_agent": "policy_agent",
        "billing_agent": "billing_agent", 
        "claims_agent": "claims_agent",
        "human_escalation_agent": "human_escalation_agent",
        "general_help_agent": "general_help_agent",
        "end": "final_answer_agent"
    }
)

# Return to Supervisor after each specialist agent
for node in ["policy_agent", "billing_agent", "claims_agent", "general_help_agent"]:
    workflow.add_edge(node, "supervisor_agent")

# Final answer agent → END
workflow.add_edge("final_answer_agent", END)

# Human escalation → END
workflow.add_edge("human_escalation_agent", END)

# Compile the workflow
app = workflow.compile()

