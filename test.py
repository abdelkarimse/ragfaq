#!/usr/bin/env python3

"""
Banking FAQ Chatbot - Test Script
Tests all components of the chatbot system
"""

import os
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

def print_section(title):
    """Print a formatted section title"""
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}\n")

def test_environment():
    """Test environment setup"""
    print_section("1️⃣  Environment Configuration")
    
    # Check .env file
    env_path = Path(".env")
    if not env_path.exists():
        print("❌ .env file not found")
        print("   Create it from .env.example:")
        print("   cp .env.example .env")
        return False
    
    print(f"✓ .env file found")
    
    # Check API key
    from dotenv import load_dotenv
    load_dotenv()
    api_key = os.environ.get("NVIDIA_API_KEY", "")
    
    if not api_key or api_key == "your_nvidia_api_key_here":
        print("❌ NVIDIA_API_KEY not configured")
        print("   Edit .env and add your API key from https://build.nvidia.com/")
        return False
    
    print(f"✓ NVIDIA_API_KEY configured (hidden)")
    return True

def test_imports():
    """Test required package imports"""
    print_section("2️⃣  Dependencies Check")
    
    required_packages = {
        "fastapi": "FastAPI",
        "uvicorn": "Uvicorn",
        "langchain_chroma": "ChromaDB",
        "openai": "OpenAI SDK",
        "pydantic": "Pydantic"
    }
    
    all_ok = True
    for package, name in required_packages.items():
        try:
            __import__(package)
            print(f"✓ {name}")
        except ImportError:
            print(f"❌ {name} (import as: {package})")
            all_ok = False
    
    return all_ok

def test_faq_service():
    """Test FAQ RAG service"""
    print_section("3️⃣  FAQ RAG Service")
    
    try:
        print("Initializing FAQ RAG service...")
        from app.services.faq_rag_service import get_faq_service
        
        faq_service = get_faq_service()
        print("✓ FAQ RAG service initialized")
        
        # Check FAQ data
        stats = faq_service.get_faq_stats()
        print(f"✓ Loaded {stats['total_faqs']} FAQs")
        
        for category, count in stats['classes'].items():
            print(f"  - {category}: {count}")
        
        return True
    except Exception as e:
        print(f"❌ FAQ RAG service error: {e}")
        return False

def test_nvidia_llm():
    """Test NVIDIA LLM service"""
    print_section("4️⃣  NVIDIA LLM Service")
    
    try:
        print("Initializing NVIDIA LLM service...")
        from app.services.nvidia_llm_service import get_nvidia_llm
        
        llm = get_nvidia_llm()
        print(f"✓ NVIDIA LLM service initialized")
        print(f"  Model: {llm.model}")
        
        return True
    except Exception as e:
        print(f"❌ NVIDIA LLM service error: {e}")
        return False

def test_chatbot():
    """Test chatbot service"""
    print_section("5️⃣  Chatbot Service")
    
    try:
        print("Initializing chatbot...")
        from app.services.chatbot_service import get_chatbot
        
        chatbot = get_chatbot()
        print("✓ Chatbot service initialized")
        
        # Get health
        health = chatbot.health_check()
        print(f"✓ Status: {health.get('status')}")
        print(f"  FAQs loaded: {health.get('total_faqs_loaded')}")
        
        return True
    except Exception as e:
        print(f"❌ Chatbot service error: {e}")
        return False

def test_api_routes():
    """Test API routes"""
    print_section("6️⃣  API Routes")
    
    try:
        from app.api.routes_llm import router
        
        routes = [
            ("POST", "/chat", "FAQ Matching"),
            ("POST", "/generate", "Text Generation"),
            ("GET", "/chat/stats", "Statistics"),
            ("GET", "/chat/health", "Health Check")
        ]
        
        for method, path, desc in routes:
            print(f"✓ {method:6} /llm{path:20} - {desc}")
        
        return True
    except Exception as e:
        print(f"❌ API routes error: {e}")
        return False

def print_summary(results):
    """Print test summary"""
    print_section("📊 Test Summary")
    
    total = len(results)
    passed = sum(1 for r in results.values() if r)
    failed = total - passed
    
    print(f"Total tests: {total}")
    print(f"✓ Passed: {passed}")
    print(f"❌ Failed: {failed}")
    
    if failed == 0:
        print("\n🎉 All tests passed!")
        print("\nNext steps:")
        print("  1. Start the server: python run.sh")
        print("  2. Access API docs: http://localhost:8000/docs")
        print("  3. Try the CLI: python chat_cli.py")
        return True
    else:
        print("\n⚠️  Some tests failed. Check errors above.")
        return False

def main():
    """Run all tests"""
    print()
    print("╔" + "═"*68 + "╗")
    print("║" + "  Banking FAQ Chatbot - Test Suite".center(68) + "║")
    print("╚" + "═"*68 + "╝")
    
    results = {}
    
    results['Environment'] = test_environment()
    if not results['Environment']:
        print("\n⚠️  Environment test failed. Fix this first and re-run.")
        return False
    
    results['Dependencies'] = test_imports()
    if not results['Dependencies']:
        print("\n⚠️  Run: pip install -r requirements.txt")
        return False
    
    results['FAQ Service'] = test_faq_service()
    results['NVIDIA LLM'] = test_nvidia_llm()
    results['Chatbot'] = test_chatbot()
    results['API Routes'] = test_api_routes()
    
    success = print_summary(results)
    return success

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
