"""
Main Execution Script for Multi-Agent Insurance Support System
"""

from workflow import app
from datetime import datetime


def run_test_query(query):
    """Test the system with a query"""
    initial_state = {
        "n_iteration": 0,
        "messages": [],
        "user_input": query,
        "user_intent": "",
        "claim_id": "",
        "next_agent": "supervisor_agent",
        "extracted_entities": {},
        "database_lookup_result": {},
        "requires_human_escalation": False,
        "escalation_reason": "",
        "escalate_to_human": False,
        "needs_clarification": False,
        "clarification_question": "",
        "user_clarification": "",
        "billing_amount": None,
        "payment_method": None,
        "billing_frequency": None,
        "invoice_date": None,
        "conversation_history": f"User: {query}",
        "task": "Help user with their query",
        "final_answer": "",
        "timestamp": datetime.now().isoformat(),
        "policy_number": None,
        "customer_id": None,
        "retrieved_faqs": None
    }
    
    print(f"\n{'='*50}")
    print(f"QUERY: {query}")
    print(f"{'='*50}\n")
    
    # Run the graph
    final_state = app.invoke(initial_state)
    
    # Print the response
    print("\n" + "="*50)
    print("---FINAL RESPONSE---")
    print("="*50)
    final_answer = final_state.get("final_answer", "No final answer generated.")
    print(final_answer)
    print("="*50 + "\n")
    
    return final_state


def interactive_mode():
    """Run the system in interactive mode"""
    print("="*60)
    print("Multi-Agent Insurance Support System")
    print("Type 'exit' or 'quit' to end the conversation")
    print("="*60 + "\n")
    
    conversation_history = ""
    
    while True:
        user_input = input("You: ").strip()
        
        if user_input.lower() in ['exit', 'quit', 'bye']:
            print("\nThank you for using our insurance support system. Goodbye!")
            break
        
        if not user_input:
            continue
        
        # Build state with conversation history
        initial_state = {
            "n_iteration": 0,
            "messages": [],
            "user_input": user_input,
            "user_intent": "",
            "claim_id": "",
            "next_agent": "supervisor_agent",
            "extracted_entities": {},
            "database_lookup_result": {},
            "requires_human_escalation": False,
            "escalation_reason": "",
            "escalate_to_human": False,
            "needs_clarification": False,
            "clarification_question": "",
            "user_clarification": "",
            "billing_amount": None,
            "payment_method": None,
            "billing_frequency": None,
            "invoice_date": None,
            "conversation_history": conversation_history + f"\nUser: {user_input}",
            "task": "Help user with their query",
            "final_answer": "",
            "timestamp": datetime.now().isoformat(),
            "policy_number": None,
            "customer_id": None,
            "retrieved_faqs": None
        }
        
        # Run the graph
        final_state = app.invoke(initial_state)
        
        # Update conversation history
        conversation_history = final_state.get("conversation_history", conversation_history)
        
        # Print response
        final_answer = final_state.get("final_answer", "")
        if final_answer:
            print(f"\nAssistant: {final_answer}\n")
        else:
            # Get last message if no final answer
            messages = final_state.get("messages", [])
            if messages:
                last_msg = messages[-1]
                if isinstance(last_msg, tuple) and len(last_msg) == 2:
                    print(f"\nAssistant: {last_msg[1]}\n")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        # Run with query as argument
        query = " ".join(sys.argv[1:])
        run_test_query(query)
    else:
        # Run in interactive mode
        interactive_mode()

