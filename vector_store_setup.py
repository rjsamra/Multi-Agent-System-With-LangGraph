"""
Vector Store Setup Module
Sets up ChromaDB for FAQ retrieval using RAG
"""

import chromadb
from datasets import load_dataset
import pandas as pd
from tqdm import tqdm
import os


def setup_vector_store(num_samples=200, collection_name="insurance_FAQ_collection", db_path="./chroma_db"):
    """
    Setup ChromaDB vector store with FAQ data
    
    Args:
        num_samples: Number of FAQ samples to use
        collection_name: Name of the ChromaDB collection
        db_path: Path to store ChromaDB data
    """
    # Setting up the Chromadb
    chroma_client = chromadb.PersistentClient(path=db_path)
    
    # Get or create collection
    collection = chroma_client.get_or_create_collection(name=collection_name)
    
    print(f"📚 Loading InsuranceQA-v2 dataset from Hugging Face...")
    # Load the dataset from Hugging Face
    ds = load_dataset("deccan-ai/insuranceQA-v2")
    
    # Combine all splits into a single DataFrame
    df = pd.concat([split.to_pandas() for split in ds.values()], ignore_index=True)
    df["combined"] = "Question: " + df["input"] + " \n Answer:  " + df["output"]
    
    print(f"📊 Total dataset size: {len(df)}")
    print(f"🎯 Sampling {num_samples} FAQs for vector store...")
    
    # Sample FAQs for testing
    df = df.sample(num_samples, random_state=42).reset_index(drop=True)
    
    # Clear existing collection if it exists
    try:
        chroma_client.delete_collection(name=collection_name)
        collection = chroma_client.create_collection(name=collection_name)
    except:
        collection = chroma_client.get_or_create_collection(name=collection_name)
    
    # Add data to collection in batches
    batch_size = 100
    print(f"💾 Adding {len(df)} FAQs to vector store in batches of {batch_size}...")
    
    for i in tqdm(range(0, len(df), batch_size)):
        batch_df = df.iloc[i:i+batch_size]
        collection.add(
            documents=batch_df["combined"].tolist(),
            metadatas=[{"question": q, "answer": a} for q, a in zip(batch_df["input"], batch_df["output"])],
            ids=[f"faq_{j}" for j in range(i, min(i+batch_size, len(df)))]
        )
    
    print(f"✅ Vector store setup complete! Added {len(df)} FAQs to collection '{collection_name}'")
    return collection, chroma_client


def test_vector_store(collection, query="What does life insurance cover?", n_results=3):
    """Test the vector store retrieval"""
    print(f"\n🔍 Testing vector store with query: '{query}'")
    results = collection.query(
        query_texts=[query],
        n_results=n_results,
    )
    
    print(f"\n📋 Retrieved {len(results['metadatas'][0])} results:\n")
    for i, m in enumerate(results["metadatas"][0]):
        print(f"Result {i+1}:")
        print(f"Distance: {results['distances'][0][i]:.4f}")
        print(f"Q: {m['question']}")
        print(f"A: {m['answer'][:200]}...")  # Truncate long answers
        print("-" * 50)
    
    return results


if __name__ == "__main__":
    # Setup vector store
    collection, chroma_client = setup_vector_store(num_samples=200)
    
    # Test retrieval
    test_vector_store(collection, "What does life insurance cover?")

