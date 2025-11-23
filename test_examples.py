"""
Test Examples for Multi-Agent Insurance Support System
Run various test queries to demonstrate system capabilities
"""

from main import run_test_query


def run_all_examples():
    """Run a series of example queries"""
    
    examples = [
        {
            "name": "Billing Query - Premium Information",
            "query": "What is the premium of my auto insurance policy?",
            "description": "Tests billing agent with policy number clarification"
        },
        {
            "name": "General FAQ Query",
            "query": "In general, what does life insurance cover?",
            "description": "Tests general help agent with RAG retrieval"
        },
        {
            "name": "Human Escalation",
            "query": "I want to talk to human executive",
            "description": "Tests human escalation agent"
        },
        {
            "name": "Policy Details Query",
            "query": "What are the details of my policy POL000004?",
            "description": "Tests policy agent with existing policy number"
        },
        {
            "name": "Claims Status Query",
            "query": "What is the status of my claim?",
            "description": "Tests claims agent with clarification"
        }
    ]
    
    print("="*70)
    print("Multi-Agent Insurance Support System - Test Examples")
    print("="*70 + "\n")
    
    for i, example in enumerate(examples, 1):
        print(f"\n{'='*70}")
        print(f"Example {i}: {example['name']}")
        print(f"Description: {example['description']}")
        print(f"{'='*70}\n")
        
        try:
            result = run_test_query(example['query'])
            print(f"\n✅ Example {i} completed successfully\n")
        except Exception as e:
            print(f"\n❌ Example {i} failed with error: {e}\n")
        
        # Pause between examples
        if i < len(examples):
            input("Press Enter to continue to next example...")
    
    print("\n" + "="*70)
    print("All test examples completed!")
    print("="*70)


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--all":
        run_all_examples()
    else:
        print("Usage: python test_examples.py --all")
        print("\nOr run individual queries with:")
        print("  python main.py 'your query here'")

