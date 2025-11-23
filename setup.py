"""
Setup script to initialize the insurance support system
Run this first to set up the database and vector store
"""

import os
from data_generation import generate_sample_data, setup_insurance_database
from vector_store_setup import setup_vector_store


def main():
    print("="*60)
    print("Setting up Multi-Agent Insurance Support System")
    print("="*60 + "\n")
    
    # Step 1: Generate and setup SQLite database
    print("Step 1: Generating synthetic insurance data...")
    sample_data = generate_sample_data()
    
    print("\nStep 2: Setting up SQLite database...")
    setup_insurance_database(sample_data)
    
    # Step 2: Setup vector store
    print("\nStep 3: Setting up ChromaDB vector store...")
    collection, chroma_client = setup_vector_store(num_samples=200)
    
    # Test the setup
    print("\nStep 4: Testing vector store retrieval...")
    from vector_store_setup import test_vector_store
    test_vector_store(collection, "What does life insurance cover?")
    
    print("\n" + "="*60)
    print("✅ Setup complete! You can now run the main system.")
    print("="*60)
    print("\nTo run the system:")
    print("  python main.py                    # Interactive mode")
    print("  python main.py 'your query here'  # Single query mode")
    print("\nTo start Phoenix monitoring (optional):")
    print("  phoenix serve")
    print("  Then visit http://localhost:6006")


if __name__ == "__main__":
    main()

