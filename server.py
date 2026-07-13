"""
Phase 4: Local OpenAI-Compatible Server for MLX Model

Serves the custom Defensive Architect model via an OpenAI-compatible API
for integration with tools like Aider, Cursor, and other AI assistants.
"""

import os
import sys
import uuid
import asyncio
from typing import List, Dict, Any, Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import uvicorn


# MLX imports - load lazily to avoid import errors
mlx_lm_loaded = False
model = None
tokenizer = None


class ChatMessage(BaseModel):
    """Chat message."""
    role: str = Field(..., description="Message role (user, assistant, system)")
    content: str = Field(..., description="Message content")


class ChatCompletionRequest(BaseModel):
    """OpenAI-compatible chat completion request."""
    model: str = Field(default="defensive-architect", description="Model name")
    messages: List[ChatMessage] = Field(..., description="Conversation messages")
    temperature: float = Field(default=0.7, ge=0, le=2, description="Sampling temperature")
    max_tokens: int = Field(default=2048, gt=0, description="Maximum tokens to generate")
    top_p: float = Field(default=0.9, gt=0, le=1, description="Top-p sampling")
    frequency_penalty: float = Field(default=0.0, ge=-2, le=2, description="Frequency penalty")
    presence_penalty: float = Field(default=0.0, ge=-2, le=2, description="Presence penalty")
    stop: Optional[List[str]] = Field(default=None, description="Stop sequences")
    stream: bool = Field(default=False, description="Stream response")


class ChatCompletionResponseChoice(BaseModel):
    """Chat completion response choice."""
    index: int
    message: ChatMessage
    finish_reason: str


class ChatCompletionResponse(BaseModel):
    """OpenAI-compatible chat completion response."""
    id: str = Field(default_factory=lambda: f"chatcmpl-{uuid.uuid4().hex[:8]}")
    object: str = "chat.completion"
    created: int = Field(default_factory=lambda: int(__import__('time').time()))
    model: str
    choices: List[ChatCompletionResponseChoice]
    
    class Config:
        json_schema_extra = {
            "example": {
                "id": "chatcmpl-abc123",
                "object": "chat.completion",
                "created": 1234567890,
                "model": "defensive-architect",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "..."
                        },
                        "finish_reason": "stop"
                    }
                ]
            }
        }


class UsageInfo(BaseModel):
    """Token usage information."""
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatCompletionResponseWithUsage(ChatCompletionResponse):
    """Chat completion response with usage info."""
    usage: UsageInfo


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler for model loading."""
    global model, tokenizer, mlx_lm_loaded
    
    # Startup
    print("="*60)
    print("Defensive Architect Server - Starting")
    print("="*60)
    
    # Get model path from environment or use default
    model_path = os.environ.get("MODEL_PATH", "./Qwen3.6-35B-Agentic-6bit-mlx")
    
    print(f"Loading model from: {model_path}")
    
    try:
        import mlx_lm
        from mlx_lm import load, generate
        
        # Load model
        model, tokenizer = load(model_path)
        mlx_lm_loaded = True
        
        print(f"✓ Model loaded successfully")
        print(f"  Model: {model_path}")
        print(f"  Parameters: ~35B")
        print(f"="*60)
        
    except ImportError:
        print("✗ MLX not installed. Install with: pip install mlx-lm")
        raise
    except Exception as e:
        print(f"✗ Failed to load model: {e}")
        raise
    
    yield
    
    # Shutdown
    print("\nShutting down...")
    model = None
    tokenizer = None


def create_app():
    """Create FastAPI application."""
    app = FastAPI(
        title="Defensive Architect API",
        description="OpenAI-compatible API for the Defensive Architect model",
        version="1.0.0",
        lifespan=lifespan,
    )
    
    return app


app = create_app()


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "status": "healthy",
        "model": "defensive-architect",
        "api": "openai-compatible"
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "mlx_loaded": mlx_lm_loaded,
        "model_loaded": model is not None
    }


@app.get("/v1/models")
async def list_models():
    """List available models."""
    return {
        "object": "list",
        "data": [
            {
                "id": "defensive-architect",
                "object": "model",
                "owned_by": "local",
                "permissions": []
            }
        ]
    }


@app.post("/v1/chat/completions", response_model=ChatCompletionResponseWithUsage)
async def chat_completion(request: ChatCompletionRequest):
    """Handle chat completion requests."""
    global model, tokenizer
    
    if not mlx_lm_loaded or model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        import mlx_lm
        from mlx_lm import generate
        
        # Apply chat template
        messages = [{"role": m.role, "content": m.content} for m in request.messages]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False)
        
        # Generate response
        kwargs = {
            "model": model,
            "tokenizer": tokenizer,
            "prompt": prompt,
            "max_tokens": request.max_tokens,
            "temp": request.temperature,
            "top_p": request.top_p,
        }
        
        if request.stop:
            kwargs["stop"] = request.stop
        
        # Run generation
        output = generate(**kwargs)
        
        # Extract just the assistant response
        full_text = tokenizer.decode(output)
        assistant_response = full_text[len(prompt):].strip()
        
        # Count tokens (approximate)
        prompt_tokens = len(tokenizer.encode(prompt))
        completion_tokens = len(tokenizer.encode(assistant_response))
        
        return ChatCompletionResponseWithUsage(
            model="defensive-architect",
            choices=[
                ChatCompletionResponseChoice(
                    index=0,
                    message=ChatMessage(role="assistant", content=assistant_response),
                    finish_reason="stop"
                )
            ],
            usage=UsageInfo(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens
            )
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/v1/completions")
async def text_completion(request: ChatCompletionRequest):
    """Handle legacy text completion requests."""
    # Convert to chat format
    chat_request = ChatCompletionRequest(
        model=request.model,
        messages=[
            ChatMessage(role="user", content=request.messages[0].content if request.messages else "")
        ],
        temperature=request.temperature,
        max_tokens=request.max_tokens,
        top_p=request.top_p,
    )
    
    response = await chat_completion(chat_request)
    
    # Convert to legacy format
    return {
        "id": response.id,
        "object": "text_completion",
        "created": response.created,
        "model": response.model,
        "choices": [
            {
                "text": choice.message.content,
                "index": choice.index,
                "finish_reason": choice.finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
            "total_tokens": response.usage.total_tokens,
        }
    }


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Defensive Architect Server")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind to")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind to")
    parser.add_argument("--model-path", help="Path to MLX model")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload")
    
    args = parser.parse_args()
    
    # Set model path environment variable
    if args.model_path:
        os.environ["MODEL_PATH"] = args.model_path
    
    print(f"\nStarting Defensive Architect Server")
    print(f"  Host: {args.host}")
    print(f"  Port: {args.port}")
    print(f"  API: http://{args.host}:{args.port}/v1/chat/completions")
    print(f"  Docs: http://{args.host}:{args.port}/docs")
    print()
    
    uvicorn.run(
        "server:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )


if __name__ == "__main__":
    main()
