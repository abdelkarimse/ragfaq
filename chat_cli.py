#!/usr/bin/env python3
"""
Banking FAQ Chatbot CLI
Interactive terminal interface for querying the chatbot API

Usage:
    python chat_cli.py                    # Interactive mode
    python chat_cli.py "Your question"   # Single query mode
    python chat_cli.py --stats            # Show statistics
    python chat_cli.py --health           # Check health
    python chat_cli.py --help             # Show help
"""

import requests
import sys
import argparse
from datetime import datetime
from typing import Dict, Optional

# Configuration
API_BASE = "http://localhost:8000/llm"
TIMEOUT = 30
SEPARATOR = "=" * 80
COLORS = {
    'RESET': '\033[0m',
    'GREEN': '\033[92m',
    'RED': '\033[91m',
    'BLUE': '\033[94m',
    'YELLOW': '\033[93m',
    'BOLD': '\033[1m',
}


def colored(text: str, color: str) -> str:
    """Return colored text if terminal supports it"""
    if color in COLORS:
        return f"{COLORS[color]}{text}{COLORS['RESET']}"
    return text


def print_header(text: str):
    """Print a formatted header"""
    print(f"\n{SEPARATOR}")
    print(f"  {colored(text, 'BOLD')}")
    print(f"{SEPARATOR}\n")


def print_success(msg: str):
    """Print success message"""
    print(colored(f"✓ {msg}", 'GREEN'))


def print_error(msg: str):
    """Print error message"""
    print(colored(f"✗ {msg}", 'RED'))


def print_warning(msg: str):
    """Print warning message"""
    print(colored(f"⚠ {msg}", 'YELLOW'))


def print_info(head: str, content: str = ""):
    """Print info message"""
    icon = colored("ℹ", 'BLUE')
    if content:
        print(f"{icon} {colored(head, 'BOLD')}")
        print(f"  {content}")
    else:
        print(f"{icon} {head}")


def check_api_availability() -> bool:
    """Check if the API server is available"""
    try:
        response = requests.get(f"{API_BASE}/chat/health", timeout=5)
        return response.status_code == 200
    except Exception:
        return False


def query_chatbot(question: str) -> Dict:
    """
    Query the chatbot with a question
    
    Args:
        question: The banking question
    
    Returns:
        Response dictionary
    """
    try:
        response = requests.post(
            f"{API_BASE}/chat",
            json={"question": question},
            timeout=TIMEOUT
        )
        
        if response.status_code == 200:
            return response.json()
        else:
            return {
                'success': False,
                'message': f'API Error: {response.status_code}',
                'response': 'Failed to process your question.'
            }
            
    except requests.Timeout:
        return {
            'success': False,
            'message': 'Request timeout',
            'response': 'The API server is taking too long to respond.'
        }
    except Exception as e:
        return {
            'success': False,
            'message': str(e),
            'response': 'An error occurred while querying the chatbot.'
        }


def print_response(response_data: Dict):
    """Print formatted chatbot response"""
    if response_data.get('success'):
        print_success("Match found!\n")
        
        confidence = response_data.get('confidence', 0)
        confidence_bar = "█" * int(confidence * 10) + "░" * (10 - int(confidence * 10))
        
        print(f"Confidence: [{confidence_bar}] {confidence:.1%}")
        print(f"Category: {response_data.get('category', 'N/A')}")
        print()
        
        print(colored("📝 Similar Question in FAQ:", 'BOLD'))
        print(f"  {response_data.get('source_question', 'N/A')}\n")
        
        print(colored("💬 Answer:", 'BOLD'))
        answer = response_data.get('response', '')
        # Wrap long lines
        for line in answer.split('\n'):
            if line:
                print(f"  {line}")
        print()
        
        if 'warning' in response_data:
            print_warning(response_data['warning'], )
            print()
    else:
        print_error("No matching FAQ found\n")
        msg = response_data.get('message', 'Unknown error')
        print(f"Reason: {msg}\n")


def show_health():
    """Display health status"""
    try:
        response = requests.get(f"{API_BASE}/chat/health", timeout=5)
        if response.status_code == 200:
            health = response.json()
            
            print_header("🏥 Chatbot Health Status")
            
            status = health.get('status', 'unknown').upper()
            if status == 'READY':
                print_success(f"Status: {status}")
            else:
                print_warning(f"Status: {status}")
            
            print_info("FAQs Loaded", str(health.get('total_faqs_loaded', 0)))
            print_info("Embedding Model", health.get('embedding_model', 'N/A'))
            
            categories = health.get('categories', {})
            if categories:
                print_info("Categories")
                for cat, count in categories.items():
                    print(f"    • {cat.capitalize()}: {count} FAQs")
            print()
        else:
            print_error(f"Health check failed: {response.status_code}\n")
    except Exception as e:
        print_error(f"Connection failed: {e}\n")


def show_stats():
    """Display chatbot statistics"""
    try:
        response = requests.get(f"{API_BASE}/chat/stats", timeout=5)
        if response.status_code == 200:
            stats = response.json()
            
            print_header("📊 Chatbot Statistics")
            
            total = stats.get('total_faqs', 0)
            print_info("Total FAQs", str(total))
            print()
            
            categories = stats.get('categories', {})
            if categories:
                print(colored("FAQs by Category:", 'BOLD'))
                # Sort by count (descending)
                sorted_cats = sorted(categories.items(), key=lambda x: x[1], reverse=True)
                max_count = max(c[1] for c in sorted_cats) if sorted_cats else 1
                
                for category, count in sorted_cats:
                    bar = "█" * int(count / max_count * 20) if max_count > 0 else ""
                    pct = (count / total * 100) if total > 0 else 0
                    print(f"  {category.capitalize():15} {bar:20} {count:3} ({pct:5.1f}%)")
                print()
        else:
            print_error(f"Stats retrieval failed: {response.status_code}\n")
    except Exception as e:
        print_error(f"Connection failed: {e}\n")


def interactive_mode():
    """Run interactive chatbot mode"""
    print_header("🤖 Banking FAQ Chatbot - Interactive Mode")
    
    print(colored("Available Commands:", 'BOLD'))
    print("  • Type your question and press Enter")
    print("  • Type 'stats' to see FAQ statistics")
    print("  • Type 'health' to check system health")
    print("  • Type 'help' to show available commands")
    print("  • Type 'quit' or 'exit' to exit")
    print()
    
    while True:
        try:
            # Use custom readline if possible for better experience
            user_input = input(colored("You: ", 'BLUE')).strip()
            
            if not user_input:
                continue
            
            command = user_input.lower()
            
            if command in ['quit', 'exit']:
                print()
                print_success("Thank you for using Banking FAQ Chatbot!")
                print()
                sys.exit(0)
            
            elif command == 'stats':
                show_stats()
            
            elif command == 'health':
                show_health()
            
            elif command in ['help', '?']:
                print("\n" + colored("Available Commands:", 'BOLD'))
                print("  • stats  - Show FAQ statistics")
                print("  • health - Check system health")
                print("  • help   - Show this help message")
                print("  • quit   - Exit the chatbot")
                print("  • <question> - Ask a banking question\n")
            
            else:
                # Regular question
                print()
                query_chatbot(user_input)
                print()
                
        except KeyboardInterrupt:
            print()
            print()
            print_success("Thank you for using Banking FAQ Chatbot!")
            print()
            sys.exit(0)


def single_query_mode(question: str):
    """Run a single query and exit"""
    print_header("🤖 Banking FAQ Chatbot")
    result = query_chatbot(question)
    print_response(result)


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description="Banking FAQ Chatbot - Terminal Interface",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python chat_cli.py                          # Interactive mode
  python chat_cli.py "How to open an account?"  # Single question
  python chat_cli.py --stats                  # Show statistics
  python chat_cli.py --health                 # Check health status
        """
    )
    
    parser.add_argument(
        'question',
        nargs='?',
        help='Banking question to ask (if not provided, enters interactive mode)'
    )
    parser.add_argument(
        '--stats',
        action='store_true',
        help='Show FAQ statistics'
    )
    parser.add_argument(
        '--health',
        action='store_true',
        help='Check chatbot health status'
    )
    
    args = parser.parse_args()
    
    # Check API availability
    print("Checking API availability...")
    if not check_api_availability():
        print()
        print_error("Cannot connect to API server")
        print()
        print("Make sure the FastAPI server is running:")
        print(colored("  cd /path/to/formation_llm", 'YELLOW'))
        print(colored("  python -m app.main", 'YELLOW'))
        print()
        sys.exit(1)
    
    print_success("API is available\n")
    
    # Route to appropriate mode
    if args.stats:
        show_stats()
    elif args.health:
        show_health()
    elif args.question:
        single_query_mode(args.question)
    else:
        interactive_mode()


if __name__ == "__main__":
    main()
