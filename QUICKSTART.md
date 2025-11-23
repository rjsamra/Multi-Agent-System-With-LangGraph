# Quick Start Guide

## 1. Installation

```bash
# Install dependencies
pip install -r requirements.txt
```

## 2. Environment Setup

Create a `.env` file:

```bash
OPEN_AI_KEY=your_openai_api_key_here
PHOENIX_COLLECTOR_ENDPOINT=http://127.0.0.1:6006/v1/traces
```

## 3. Initialize System

```bash
python setup.py
```

This creates:
- SQLite database with synthetic insurance data
- ChromaDB vector store with FAQ data

## 4. Run the System

### Interactive Mode
```bash
python main.py
```

### Single Query
```bash
python main.py "What is the premium of my auto insurance policy?"
```

### Run Test Examples
```bash
python test_examples.py --all
```

## 5. (Optional) Start Monitoring

In a separate terminal:
```bash
phoenix serve
```

Visit http://localhost:6006 to view traces.

## Example Queries

- **Billing**: "What is the premium of my auto insurance policy?"
- **General FAQ**: "In general, what does life insurance cover?"
- **Claims**: "What is the status of my claim CLM000001?"
- **Policy**: "What are the details of my policy POL000004?"
- **Escalation**: "I want to talk to human executive"

## Troubleshooting

- **Database not found**: Run `python setup.py`
- **API errors**: Check `.env` file has correct `OPEN_AI_KEY`
- **Import errors**: Ensure all dependencies are installed: `pip install -r requirements.txt`

