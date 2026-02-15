from pydantic import BaseModel, Field
from typing import Optional, Literal, Dict

# ============ LLM Schemas ============
class LLMRequest(BaseModel):
    prompt: str = Field(..., example="Write a short story about AI.")
    model: Literal["ollama", 'nvidia',"ragwithollama",'ragwithnvidia'] 

class LLMResponse(BaseModel):
    response: str = Field(..., example="Once upon a time, AI...")


# ============ Generation Schemas ============
class GenerateRequest(BaseModel):
    """Request schema for text generation"""
    prompt: str = Field(..., example="What is artificial intelligence?")
    temperature: float = Field(0.7, ge=0.0, le=2.0, example=0.7)
    max_tokens: int = Field(1024, ge=1, le=4096, example=1024)

class GenerateResponse(BaseModel):
    """Response schema for text generation"""
    success: bool = Field(..., example=True)
    generated_text: Optional[str] = Field(None, example="Artificial intelligence is...")
    model: str = Field(..., example="openai/gpt-oss-120b")
    error: Optional[str] = Field(None, example=None)


# ============ Chatbot Schemas ============
class ChatbotRequest(BaseModel):
    """Request schema for chatbot queries"""
    question: str = Field(
        ..., 
        min_length=1,
        max_length=500,
        example="What are the documents required to open a Current Account?"
    )

class ChatbotResponse(BaseModel):
    """Response schema for chatbot queries"""
    success: bool = Field(..., example=True)
    message: str = Field(..., example="FAQ found")
    response: str = Field(..., example="Following documents are required...")
    source_question: Optional[str] = Field(None, example="What documents are required?")
    confidence: float = Field(..., example=0.95, ge=0.0, le=1.0)
    is_confident: bool = Field(..., example=True)
    category: Optional[str] = Field(None, example="accounts")
    warning: Optional[str] = Field(None, example="Low confidence match")

class ChatbotStatsResponse(BaseModel):
    """Response for chatbot statistics"""
    total_faqs: int = Field(..., example=100)
    categories: Dict[str, int] = Field(..., example={"accounts": 50, "loans": 30})

class ChatbotHealthResponse(BaseModel):
    """Response for chatbot health check"""
    status: str = Field(..., example="ready")
    total_faqs_loaded: int = Field(..., example=100)
    categories: Dict[str, int] = Field(..., example={"accounts": 50})
    embedding_model: Optional[str] = Field(None, example="nvidia/llama-3.2-nemoretriever-300m-embed-v2")
    generation_model: Optional[str] = Field(None, example="openai/gpt-oss-120b")
