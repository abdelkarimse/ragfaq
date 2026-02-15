#!/bin/bash

# Banking FAQ Chatbot - Quick Run Script
# This script runs the FastAPI server with proper error checking

set -e

# Colors for output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

print_success() {
    echo -e "${GREEN}✓ $1${NC}"
}

print_error() {
    echo -e "${RED}✗ $1${NC}"
}

print_info() {
    echo -e "${BLUE}ℹ $1${NC}"
}

print_warning() {
    echo -e "${YELLOW}⚠ $1${NC}"
}

# Header
echo ""
echo "================================================================================"
echo "  Banking FAQ Chatbot with NVIDIA"
echo "================================================================================"
echo ""

# Step 1: Check Python
print_info "Checking Python installation..."
if ! command -v python3 &> /dev/null; then
    print_error "Python 3 is not installed"
    exit 1
fi
PYTHON_VERSION=$(python3 --version | cut -d' ' -f2)
print_success "Python $PYTHON_VERSION found"
echo ""

# Step 2: Check .env file
print_info "Checking environment configuration..."
if [ ! -f ".env" ]; then
    print_warning ".env file not found"
    echo "Creating .env from template..."
    cp .env.example .env
    print_info "Created .env - Please add your NVIDIA_API_KEY"
fi

# Check if NVIDIA_API_KEY is set
if ! grep -q "NVIDIA_API_KEY=" .env || grep "NVIDIA_API_KEY=your_" .env > /dev/null; then
    print_error "NVIDIA_API_KEY not configured in .env"
    echo ""
    echo "Please set your API key:"
    echo "  1. Get key from https://build.nvidia.com/"
    echo "  2. Edit .env file"
    echo "  3. Add: NVIDIA_API_KEY=your_actual_key"
    echo ""
    exit 1
fi
print_success "NVIDIA_API_KEY configured"
echo ""

# Step 3: Check dependencies
print_info "Checking Python dependencies..."
if ! python3 -c "import fastapi" 2>/dev/null; then
    print_warning "Dependencies not installed"
    echo "Installing: pip install -r requirements.txt"
    pip install -r requirements.txt
fi
print_success "All dependencies available"
echo ""

# Step 4: Test NVIDIA API connection (optional - will try but not block)
print_info "Testing NVIDIA API connection..."
export $(grep -v '^#' .env | grep -v '^$' | xargs)
if python3 << 'PYTHON_SCRIPT'
import os
from openai import OpenAI

api_key = os.environ.get('NVIDIA_API_KEY')
if not api_key or api_key == 'your_nvidia_api_key_here':
    print("⚠ No valid API key configured - using placeholder")
    exit(0)

try:
    client = OpenAI(
        api_key=api_key,
        base_url="https://integrate.api.nvidia.com/v1"
    )
    # Quick test
    response = client.embeddings.create(
        input=["test"],
        model="nvidia/llama-3.2-nemoretriever-300m-embed-v2",
        encoding_format="float"
    )
    print("✓ NVIDIA API connection successful")
    exit(0)
except Exception as e:
    print(f"⚠ NVIDIA API test failed: {e}")
    print("  The server can still start, but API calls will fail")
    print("  Get your API key from: https://build.nvidia.com/")
    exit(0)
PYTHON_SCRIPT
then
    if [ $? -eq 0 ]; then
        print_warning "NVIDIA API connection not fully verified (using demo mode)"
    fi
fi
echo ""

# Step 5: Start the server
print_info "Starting FastAPI server..."
echo ""
echo "================================================================================"
echo ""
print_info "Server starting on http://localhost:8000"
print_info "API Documentation: http://localhost:8000/docs"
print_info "Press Ctrl+C to stop"
echo ""

python3 -m app.main
