"""
Agent Implementations for Multi-Agent Insurance Support System
"""

import json
import logging
import re
from openai import OpenAI
import os
from dotenv import load_dotenv

from prompts import (
    SUPERVISOR_PROMPT,
    POLICY_AGENT_PROMPT,
    BILLING_AGENT_PROMPT,
    CLAIMS_AGENT_PROMPT,
    GENERAL_HELP_PROMPT,
    HUMAN_ESCALATION_PROMPT,
    FINAL_ANSWER_PROMPT
)
from llm_wrapper import run_llm
from tools import (
    ask_user,
    get_policy_details,
    get_claim_status,
    get_billing_info,
    get_payment_history,
    get_auto_policy_details
)
from monitoring import trace_agent

load_dotenv()

openai_api_key = os.getenv("OPEN_AI_KEY")
client = OpenAI(api_key=openai_api_key)

logger = logging.getLogger(__name__)


def extract_entities_from_text(text: str) -> dict:
    """Extract policy numbers, customer IDs, and claim IDs from text"""
    entities = {}
    
    # Policy number pattern: POL followed by 6 digits
    policy_match = re.search(r'POL\d{6}', text, re.IGNORECASE)
    if policy_match:
        entities['policy_number'] = policy_match.group().upper()
    
    # Customer ID pattern: CUST followed by 5 digits
    customer_match = re.search(r'CUST\d{5}', text, re.IGNORECASE)
    if customer_match:
        entities['customer_id'] = customer_match.group().upper()
    
    # Claim ID pattern: CLM followed by 6 digits
    claim_match = re.search(r'CLM\d{6}', text, re.IGNORECASE)
    if claim_match:
        entities['claim_id'] = claim_match.group().upper()
    
    return entities


@trace_agent
def supervisor_agent(state):
    print("---SUPERVISOR AGENT---")
    
    # Increment iteration counter
    n_iter = state.get("n_iteration", 0) + 1
    state["n_iteration"] = n_iter
    print(f"🔢 Supervisor iteration: {n_iter}")
    
    # Force end if iteration limit reached
    if n_iter >= 5:
        print("⚠️ Maximum supervisor iterations reached — escalating to human agent")
        updated_history = (
            state.get("conversation_history", "")
            + "\nAssistant: It seems this issue requires human review. Escalating to a human support specialist."
        )
        return {
            "escalate_to_human": True,
            "conversation_history": updated_history,
            "next_agent": "human_escalation_agent",
            "n_iteration": n_iter
        }
    
    # Check if we're coming from a clarification
    if state.get("needs_clarification", False):
        user_clarification = state.get("user_clarification", "")
        print(f"🔄 Processing user clarification: {user_clarification}")
        
        # Extract entities from clarification
        entities = extract_entities_from_text(user_clarification)
        if entities.get('policy_number'):
            state["policy_number"] = entities['policy_number']
        if entities.get('customer_id'):
            state["customer_id"] = entities['customer_id']
        if entities.get('claim_id'):
            state["claim_id"] = entities['claim_id']
        
        # Update conversation history with the clarification exchange
        clarification_question = state.get("clarification_question", "")
        updated_conversation = state.get("conversation_history", "") + f"\nAssistant: {clarification_question}\nUser: {user_clarification}"
        
        # Update state to clear clarification flags and update history
        updated_state = state.copy()
        updated_state["needs_clarification"] = False
        updated_state["conversation_history"] = updated_conversation
        
        # Clear clarification fields
        if "clarification_question" in updated_state:
            del updated_state["clarification_question"]
        if "user_clarification" in updated_state:
            del updated_state["user_clarification"]
            
        return updated_state
    
    user_query = state["user_input"]
    conversation_history = state.get("conversation_history", "")
    
    # Extract entities from user query and conversation history
    full_text = user_query + " " + conversation_history
    entities = extract_entities_from_text(full_text)
    
    # Update state with extracted entities
    if entities.get('policy_number'):
        state["policy_number"] = entities['policy_number']
    if entities.get('customer_id'):
        state["customer_id"] = entities['customer_id']
    if entities.get('claim_id'):
        state["claim_id"] = entities['claim_id']
    
    print(f"User Query: {user_query}")
    print(f"Conversation History: {conversation_history}")
    
    # Include the ENTIRE conversation history in the prompt
    full_context = f"Full Conversation:\n{conversation_history}"
    
    prompt = SUPERVISOR_PROMPT.format(
        conversation_history=full_context,
    )
    
    tools = [
        {
            "type": "function",
            "function": {
                "name": "ask_user",
                "description": "Ask the user for clarification or additional information when their query is unclear or missing important details. ONLY use this if essential information like policy number or customer ID is missing.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "question": {
                            "type": "string",
                            "description": "The specific question to ask the user for clarification"
                        },
                        "missing_info": {
                            "type": "string", 
                            "description": "What specific information is missing or needs clarification"
                        }
                    },
                    "required": ["question", "missing_info"]
                }
            }
        }
    ]
    
    print("🤖 Calling LLM for supervisor decision...")
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "system", "content": prompt}],
        tools=tools,
        tool_choice="auto"
    )
    
    message = response.choices[0].message
    
    # Check if supervisor wants to ask user for clarification
    if getattr(message, "tool_calls", None):
        print("🛠️ Supervisor requesting user clarification")
        for tool_call in message.tool_calls:
            if tool_call.function.name == "ask_user":
                args = json.loads(tool_call.function.arguments)
                question = args.get("question", "Can you please provide more details?")
                missing_info = args.get("missing_info", "additional information")
                
                print(f"❓ Asking user: {question}")
                
                user_response_data = ask_user(question, missing_info)
                user_response = user_response_data["context"]
                
                print(f"✅ User response: {user_response}")
                
                # Extract entities from user response
                response_entities = extract_entities_from_text(user_response)
                if response_entities.get('policy_number'):
                    state["policy_number"] = response_entities['policy_number']
                if response_entities.get('customer_id'):
                    state["customer_id"] = response_entities['customer_id']
                if response_entities.get('claim_id'):
                    state["claim_id"] = response_entities['claim_id']
                
                # Update conversation history with the question
                updated_history = conversation_history + f"\nAssistant: {question}"
                updated_history = updated_history + f"\nUser: {user_response}"
                
                return {
                    "needs_clarification": True,
                    "clarification_question": question,
                    "user_clarification": user_response,
                    "conversation_history": updated_history,
                    "policy_number": state.get("policy_number"),
                    "customer_id": state.get("customer_id"),
                    "claim_id": state.get("claim_id")
                }
    
    # If no tool calls, proceed with normal supervisor decision
    message_content = message.content
    
    try:
        parsed = json.loads(message_content)
        print("✅ Supervisor output parsed successfully")
    except json.JSONDecodeError:
        print("❌ Supervisor output invalid JSON, using fallback")
        parsed = {}
    
    next_agent = parsed.get("next_agent", "general_help_agent")
    task = parsed.get("task", "Assist the user with their query.")
    justification = parsed.get("justification", "")
    
    print(f"---SUPERVISOR DECISION: {next_agent}---")
    print(f"Task: {task}")
    print(f"Reason: {justification}")
    
    # Update conversation history with the current exchange
    updated_conversation = conversation_history + f"\nAssistant: Routing to {next_agent} for: {task}"
    print(f"➡️ Routing to: {next_agent}")
    
    return {
        "next_agent": next_agent,
        "task": task,
        "justification": justification,
        "conversation_history": updated_conversation,
        "n_iteration": n_iter,
        "policy_number": state.get("policy_number"),
        "customer_id": state.get("customer_id"),
        "claim_id": state.get("claim_id")
    }


@trace_agent
def policy_agent_node(state):
    print("---POLICY AGENT---")
    logger.info("📄 Policy agent started")
    
    prompt = POLICY_AGENT_PROMPT.format(
        task=state.get("task"),
        policy_number=state.get("policy_number", "Not provided"),
        customer_id=state.get("customer_id", "Not provided"),
        conversation_history=state.get("conversation_history", "")
    )
    
    tools = [
        {"type": "function", "function": {
            "name": "get_policy_details",
            "description": "Fetch policy info by policy number",
            "parameters": {"type": "object", "properties": {"policy_number": {"type": "string"}}}
        }},
        {"type": "function", "function": {
            "name": "get_auto_policy_details",
            "description": "Get auto policy details",
            "parameters": {"type": "object", "properties": {"policy_number": {"type": "string"}}}
        }}
    ]
    
    print("🔄 Processing policy request...")
    result = run_llm(prompt, tools, {
        "get_policy_details": get_policy_details,
        "get_auto_policy_details": get_auto_policy_details
    })
    
    print("✅ Policy agent completed")
    
    # Update conversation history
    current_history = state.get("conversation_history", "")
    updated_history = current_history + f"\nPolicy Agent: {result}"
    
    return {
        "messages": [("assistant", result)],
        "conversation_history": updated_history
    }


@trace_agent
def billing_agent_node(state):
    print("---BILLING AGENT---")
    print("TASK: ", state.get("task"))
    print("USER QUERY: ", state.get("user_input"))
    print("CONVERSATION HISTORY: ", state.get("conversation_history", ""))
    
    prompt = BILLING_AGENT_PROMPT.format(
        task=state.get("task"),
        conversation_history=state.get("conversation_history", "")
    )
    
    tools = [
        {"type": "function", "function": {
            "name": "get_billing_info",
            "description": "Retrieve billing information",
            "parameters": {"type": "object", "properties": {"policy_number": {"type": "string"}, "customer_id": {"type": "string"}}}
        }},
        {"type": "function", "function": {
            "name": "get_payment_history",
            "description": "Fetch recent payment history",
            "parameters": {"type": "object", "properties": {"policy_number": {"type": "string"}}}
        }}
    ]
    
    print("🔄 Processing billing request...")
    result = run_llm(prompt, tools, {
        "get_billing_info": get_billing_info,
        "get_payment_history": get_payment_history
    })
    
    print("✅ Billing agent completed")
    
    # Extract and preserve policy number if mentioned in the conversation
    updated_state = {"messages": [("assistant", result)]}
    
    # If we have a policy number in state, preserve it
    if state.get("policy_number"):
        updated_state["policy_number"] = state["policy_number"]
    if state.get("customer_id"):
        updated_state["customer_id"] = state["customer_id"]
        
    # Update conversation history
    current_history = state.get("conversation_history", "")
    updated_state["conversation_history"] = current_history + f"\nBilling Agent: {result}"
    
    return updated_state


@trace_agent
def claims_agent_node(state):
    logger.info("🏥 Claims agent started")
    
    prompt = CLAIMS_AGENT_PROMPT.format(
        task=state.get("task"),
        policy_number=state.get("policy_number", "Not provided"),
        claim_id=state.get("claim_id", "Not provided"),
        conversation_history=state.get("conversation_history", "")
    )
    
    tools = [
        {"type": "function", "function": {
            "name": "get_claim_status",
            "description": "Retrieve claim details",
            "parameters": {"type": "object", "properties": {"claim_id": {"type": "string"}, "policy_number": {"type": "string"}}}
        }}
    ]
    
    result = run_llm(prompt, tools, {"get_claim_status": get_claim_status})
    
    logger.info("✅ Claims agent completed")
    
    # Update conversation history
    current_history = state.get("conversation_history", "")
    updated_history = current_history + f"\nClaims Agent: {result}"
    
    return {
        "messages": [("assistant", result)],
        "conversation_history": updated_history
    }


def general_help_agent_node(state):
    print("---GENERAL HELP AGENT---")
    user_query = state.get("user_input", "")
    conversation_history = state.get("conversation_history", "")
    task = state.get("task", "General insurance support")
    
    # Import collection here to avoid circular imports
    import chromadb
    chroma_client = chromadb.PersistentClient(path="./chroma_db")
    collection = chroma_client.get_or_create_collection(name="insurance_FAQ_collection")
    
    # Step 1: Retrieve relevant FAQs from the vector DB
    print("🔍 Retrieving FAQs...")
    logger.info("🔍 Retrieving FAQs from vector database")
    results = collection.query(
        query_texts=[user_query],
        n_results=3,
        include=["metadatas", "documents", "distances"]
    )
    
    # Step 2: Format retrieved FAQs
    faq_context = ""
    if results and results.get("metadatas") and results["metadatas"][0]:
        print(f"📚 Found {len(results['metadatas'][0])} relevant FAQs")
        for i, meta in enumerate(results["metadatas"][0]):
            q = meta.get("question", "")
            a = meta.get("answer", "")
            score = results["distances"][0][i]
            faq_context += f"FAQ {i+1} (score: {score:.3f})\nQ: {q}\nA: {a}\n\n"
    else:
        print("❌ No relevant FAQs found")
        faq_context = "No relevant FAQs were found."
    
    # Step 3: Format the final prompt
    prompt = GENERAL_HELP_PROMPT.format(
        task=task,
        conversation_history=conversation_history,
        faq_context=faq_context
    )
    
    print("🤖 Calling LLM for general response...")
    final_answer = run_llm(prompt)
    
    print("✅ General help agent completed")
    
    # Update conversation history
    current_history = state.get("conversation_history", "")
    updated_history = current_history + f"\nGeneral Help Agent: {final_answer}"
    
    updated_state = {
        "messages": [("assistant", final_answer)],
        "retrieved_faqs": results.get("metadatas", []),
        "conversation_history": updated_history
    }
    
    return updated_state


@trace_agent
def human_escalation_node(state):
    print("---HUMAN ESCALATION AGENT---")
    logger.warning(f"Escalation triggered - State: { {k: v for k, v in state.items() if k != 'messages'} }")
    
    prompt = HUMAN_ESCALATION_PROMPT.format(
        task=state.get("task"),
        conversation_history=state.get("conversation_history", "")
    )
    
    print("🤖 Generating escalation response...")
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "system", "content": prompt}]
    )
    
    print("🚨 Conversation escalated to human")
    
    # Update conversation history
    current_history = state.get("conversation_history", "")
    escalation_message = response.choices[0].message.content
    updated_history = current_history + f"\nHuman Escalation Agent: {escalation_message}"
    
    return {
        "final_answer": escalation_message,
        "requires_human_escalation": True,
        "escalation_reason": "Customer requested human assistance.",
        "messages": [("assistant", escalation_message)],
        "conversation_history": updated_history
    }


@trace_agent
def final_answer_agent(state):
    """Generate a clean final summary before ending the conversation"""
    print("---FINAL ANSWER AGENT---")
    logger.info("🎯 Final answer agent started")
    
    user_query = state["user_input"]
    conversation_history = state.get("conversation_history", "")
    
    # Extract the most recent specialist response from conversation history
    # Look for patterns like "Billing Agent:", "Policy Agent:", "Claims Agent:", etc.
    specialist_response = "No response available"
    
    # Try to extract from conversation history first (most reliable)
    # Split by lines and find the last agent response
    lines = conversation_history.split('\n')
    agent_names = ["Billing Agent:", "Policy Agent:", "Claims Agent:", "General Help Agent:", "Human Escalation Agent:"]
    
    # Find the last line that starts with an agent name
    for i in range(len(lines) - 1, -1, -1):
        line = lines[i]
        for agent_name in agent_names:
            if line.startswith(agent_name):
                # Get everything after the agent name on this line and subsequent lines until next agent/assistant/user
                response_parts = [line[len(agent_name):].strip()]
                # Continue collecting lines until we hit another agent, assistant, or user
                for j in range(i + 1, len(lines)):
                    next_line = lines[j]
                    if any(next_line.startswith(name) for name in agent_names + ["Assistant:", "User:"]):
                        break
                    response_parts.append(next_line)
                specialist_response = ' '.join(response_parts).strip()
                break
        if specialist_response != "No response available":
            break
    
    # Fallback: try to get from messages if conversation history extraction failed
    if specialist_response == "No response available":
        recent_responses = []
        for msg in reversed(state.get("messages", [])):
            if isinstance(msg, tuple) and len(msg) == 2:
                role, content = msg
                if role == "assistant" and content and "clarification" not in content.lower():
                    recent_responses.append(content)
                    if len(recent_responses) >= 1:
                        break
        
        if recent_responses:
            specialist_response = recent_responses[0]
    
    # Include full conversation history for context
    prompt = FINAL_ANSWER_PROMPT.format(
        specialist_response=specialist_response,
        user_query=user_query,
    )
    
    # Add conversation history to the system message for better context
    full_prompt = prompt + f"\n\nFull Conversation History for context:\n{conversation_history}"
    
    print("🤖 Generating final summary...")
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "system", "content": full_prompt}]
    )
    
    final_answer = response.choices[0].message.content
    
    print(f"✅ Final answer: {final_answer}")
    
    # Replace all previous messages with just the final answer
    clean_messages = [("assistant", final_answer)]
    state["final_answer"] = final_answer
    state["end_conversation"] = True
    state["conversation_history"] = conversation_history + f"\nAssistant: {final_answer}"
    state["messages"] = clean_messages
    
    return state

