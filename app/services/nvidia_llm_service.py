"""
NVIDIA LLM Service - Handles text generation using NVIDIA models
Uses OpenAI client API to interface with NVIDIA endpoints
"""

from typing import Iterator, Optional
from openai import OpenAI
from ..core.config import settings
from ..utils.logger import logger


class NVIDIALLMService:
    """Service for NVIDIA-based text generation"""
    
    def __init__(self):
        """Initialize NVIDIA LLM service"""
        if not settings.nvidia_api_key:
            logger.error("NVIDIA_API_KEY not configured")
            raise ValueError("NVIDIA_API_KEY is required")
        
        self.client = OpenAI(
            api_key=settings.nvidia_api_key,
            base_url=settings.nvidia_base_url
        )
        self.model = settings.nvidia_generation_model
        logger.info(f"Initialized NVIDIA LLM with model: {self.model}")
    
    def generate(
        self,
        prompt: str,
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_tokens: int = 1024,
        stream: bool = False
    ) -> str | Iterator[str]:
        """
        Generate text using NVIDIA model
        
        Args:
            prompt: The prompt to generate text from
            temperature: Controls randomness (0-2)
            top_p: Nucleus sampling parameter (0-1)
            max_tokens: Maximum tokens to generate
            stream: Whether to stream the response
        
        Returns:
            Generated text or iterator of text chunks
        """
        try:
            logger.info(f"Generating with model: {self.model}")
            
            completion = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                stream=stream
            )
            
            if stream:
                return self._stream_response(completion)
            else:
                return completion.choices[0].message.content
        
        except Exception as e:
            logger.error(f"Error generating text: {str(e)}")
            raise
    
    def _stream_response(self, completion) -> Iterator[str]:
        """Process streaming response"""
        for chunk in completion:
            if not hasattr(chunk, "choices") or not chunk.choices:
                continue
            
            # Handle reasoning content (if present)
            delta = chunk.choices[0].delta
            if hasattr(delta, "reasoning_content") and delta.reasoning_content:
                yield delta.reasoning_content
            
            # Handle regular content
            if hasattr(delta, "content") and delta.content:
                yield delta.content
    
    def generate_stream(self, prompt: str) -> Iterator[str]:
        """
        Generate text with streaming
        
        Args:
            prompt: The prompt to generate text from
        
        Yields:
            Text chunks as they are generated
        """
        return self.generate(prompt, stream=True)
    
    def chat(
        self,
        context: str,
        question: str,
        temperature: float = 0.3,
        max_tokens: int = 512
    ) -> str:
        """
        Generate response based on context and question
        
        Args:
            context: The context/FAQ answer
            question: The user's question
            temperature: Controls randomness
            max_tokens: Maximum response length
        
        Returns:
            Generated response
        """
        prompt = f"""Based on the following context, answer the question concisely.

Context:
{context}

Question: {question}

Answer:"""
        
        return self.generate(prompt, temperature=temperature, max_tokens=max_tokens)


# Global instance
_llm_service = None


def get_nvidia_llm() -> NVIDIALLMService:
    """Get or create NVIDIA LLM service instance"""
    global _llm_service
    if _llm_service is None:
        _llm_service = NVIDIALLMService()
    return _llm_service
