#!/usr/bin/env python3
"""
Test RAG functionality locally without NVIDIA API
Uses mock embeddings for testing
"""

import sys
import time

print("=" * 60)
print("Testing RAG with Mock Embeddings")
print("=" * 60)

try:
    print("\n1️⃣  Importing modules...")
    from app.services.faq_rag_service import MockEmbeddings, get_faq_service
    from app.services.chatbot_service import get_chatbot
    print("   ✓ Imports successful")
    
    print("\n2️⃣  Initializing mock embeddings...")
    mock_emb = MockEmbeddings()
    test_embedding = mock_emb.embed_query("test question")
    print(f"   ✓ Mock embeddings working. Dimension: {len(test_embedding)}")
    
    print("\n3️⃣  Initializing FAQ RAG service...")
    faq_service = get_faq_service()
    print(f"   ✓ FAQRAGService initialized")
    print(f"   ✓ Loaded {len(faq_service.faq_data)} FAQs")
    
    print("\n4️⃣  Initializing chatbot...")
    chatbot = get_chatbot()
    print("   ✓ Chatbot initialized")
    
    print("\n5️⃣  Testing RAG retrieval...")
    test_questions = [
        "What is your account opening process?",
        "How do I apply for a loan?",
        "What are your fees?",
    ]
    
    for q in test_questions:
        print(f"\n   Question: {q}")
        result = chatbot.chat(q)
        print(f"   Response: {result['response'][:100]}...")
        print(f"   Confidence: {result['confidence']:.2f}")
    
    print("\n✅ RAG TESTING COMPLETE - All systems working!")
    print("=" * 60)
    
except Exception as e:
    print(f"\n❌ ERROR: {str(e)}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
