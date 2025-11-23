# Multi-Agent Insurance Support System

An end-to-end multi-agent AI system built with LangGraph and OpenAI API for intelligent insurance customer support. The system uses specialized agents to handle different types of insurance queries, with intelligent routing, RAG-based FAQ retrieval, and database integration.

## Features

- **Supervisor Agent**: Orchestrates and routes queries to specialized agents
- **Policy Agent**: Handles policy details, coverage, and auto insurance specifics
- **Billing Agent**: Manages billing inquiries, payment history, and invoices
- **Claims Agent**: Processes claim status and filing assistance
- **General Help Agent**: Answers FAQs using RAG with ChromaDB vector store
- **Human Escalation Agent**: Gracefully hands off complex cases to human representatives

## Architecture

```
User Query
    ↓
Supervisor Agent (Routes to appropriate specialist)
    ↓
Specialist Agent (Policy/Billing/Claims/General Help)
    ↓
Supervisor Agent (Evaluates response)
    ↓
Final Answer Agent → End
```

## Technical Stack

- **Orchestration**: LangGraph
- **LLM**: OpenAI GPT-4o-mini
- **Vector Database**: ChromaDB (for FAQ retrieval)
- **Relational Database**: SQLite (for structured insurance data)
- **Monitoring**: Arize Phoenix (optional)
- **Data Processing**: Pandas, NumPy

## Setup Instructions

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure Environment Variables

Create a `.env` file in the project root:

```env
OPEN_AI_KEY=your_openai_api_key_here
PHOENIX_COLLECTOR_ENDPOINT=http://127.0.0.1:6006/v1/traces
```

### 3. Initialize the System

Run the setup script to create the database and vector store:

```bash
python setup.py
```

This will:
- Generate synthetic insurance data (customers, policies, billing, claims)
- Create SQLite database with all tables
- Load FAQ data into ChromaDB vector store

### 4. (Optional) Start Phoenix Monitoring

In a separate terminal:

```bash
phoenix serve
```

Then visit http://localhost:6006 to view traces and monitor agent performance.

## Usage

### Interactive Mode

Run the system interactively:

```bash
python main.py
```

### Single Query Mode

Run with a specific query:

```bash
python main.py "What is the premium of my auto insurance policy?"
```

## Example Queries

1. **Billing Query**: "What is the premium of my auto insurance policy?"
2. **General FAQ**: "In general, what does life insurance cover?"
3. **Claims Query**: "What is the status of my claim CLM000001?"
4. **Policy Query**: "What are the details of my policy POL000004?"
5. **Escalation**: "I want to talk to human executive"

## Project Structure

```
multi-agent-system/
├── main.py                 # Main execution script
├── setup.py                # Setup script for database and vector store
├── workflow.py             # LangGraph workflow definition
├── agents.py               # All agent implementations
├── prompts.py              # Agent prompts
├── tools.py                # Tool functions for agents
├── llm_wrapper.py          # LLM wrapper with tool calling
├── monitoring.py           # Phoenix tracing setup
├── data_generation.py      # Synthetic data generation
├── vector_store_setup.py   # ChromaDB setup
├── requirements.txt        # Python dependencies
├── .env.example           # Environment variables template
├── insurance_support.db    # SQLite database (created after setup)
└── chroma_db/             # ChromaDB data directory (created after setup)
```

## How It Works

1. **User Query**: User submits a query
2. **Supervisor Analysis**: Supervisor agent analyzes intent and checks for missing information
3. **Clarification** (if needed): System asks user for essential missing details (e.g., policy number)
4. **Routing**: Supervisor routes to appropriate specialist agent
5. **Specialist Processing**: Specialist agent uses tools to retrieve data and generate response
6. **Evaluation**: Supervisor evaluates if the query is fully answered
7. **Final Answer**: Final answer agent creates a clean, user-friendly response
8. **End**: Conversation ends or escalates to human if needed

## Key Features

- **Context Preservation**: Maintains conversation history across all agents
- **Entity Extraction**: Automatically extracts policy numbers, customer IDs, and claim IDs
- **Intelligent Routing**: Supervisor makes smart decisions about which agent to use
- **RAG Integration**: General help agent uses semantic search for FAQ retrieval
- **Tool Calling**: Agents can call database functions to retrieve real data
- **Monitoring**: Optional Phoenix integration for tracing and debugging

## Database Schema

- **customers**: Customer personal information
- **policies**: Insurance policies (auto, home, life)
- **auto_policy_details**: Vehicle-specific policy details
- **billing**: Billing statements and invoices
- **payments**: Payment transaction records
- **claims**: Insurance claims

## Notes

- The system uses synthetic data generated during setup
- Policy numbers follow format: `POL000001` to `POL001500`
- Customer IDs follow format: `CUST00001` to `CUST01000`
- Claim IDs follow format: `CLM000001` to `CLM000300`
- The vector store uses the InsuranceQA-v2 dataset from Hugging Face

## Troubleshooting

1. **Database not found**: Run `python setup.py` first
2. **Vector store empty**: Ensure `setup.py` completed successfully
3. **OpenAI API errors**: Check your API key in `.env` file
4. **Phoenix connection errors**: Ensure Phoenix server is running if using monitoring

## License

This project is for educational and demonstration purposes.

