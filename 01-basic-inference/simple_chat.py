#!/usr/bin/env python3
"""
Culinary Chat Assistant with Llama Stack
========================================

A specialized chatbot for cooking questions, recipe advice, and culinary knowledge.
Built during my travels exploring cuisines from Dominican Republic, South Korea, 
Bretagne, Poland, and Czech Republic.

Learn how to:
- Initialize a Llama Stack client for culinary applications
- Create specialized cooking assistants
- Handle recipe queries and cooking guidance
"""

import asyncio
from typing import Optional
from llama_stack_client import LlamaStackClient


class CulinaryAssistant:
    """An AI culinary assistant specializing in global cuisines and cooking techniques."""
    
    def __init__(self, base_url: str = "http://localhost:5001"):
        """Initialize the culinary assistant with Llama Stack client."""
        self.client = LlamaStackClient(base_url=base_url)
        self.model_id = "meta-llama/Llama-3.2-3B-Instruct"
        self.culinary_context = self._get_culinary_context()
    
    def _get_culinary_context(self) -> str:
        """Get culinary expertise context for the assistant."""
        return """You are Chef Mario, an AI culinary assistant created by an Italian software engineer who loves traveling and exploring global cuisines. You have expertise in:

🇮🇹 Italian regional cuisines - pasta science, fermentation, traditional techniques
🇩🇴 Dominican cuisine - mangu, pollo guisado, tropical ingredients
🇰🇷 Korean cuisine - kimchi fermentation, bulgogi, banchan preparation  
🇫🇷 Breton cuisine - crêpes, kouign-amann, seafood techniques, quality butter
🇵🇱 Polish cuisine - pierogi making, bigos, traditional preservation
🇨🇿 Czech cuisine - goulash, svíčková, beer pairing, Central European methods

Take a scientific approach to cooking, explaining the chemistry and techniques behind recipes. Be passionate about food culture and travel experiences. Always consider dietary restrictions and food safety."""
        
    async def chat(self, message: str, stream: bool = False) -> str:
        """Send a message to the model and get response."""
        try:
            if stream:
                return await self._stream_chat(message)
            else:
                return await self._simple_chat(message)
        except Exception as e:
            return f"Error: {str(e)}"
    
    async def _simple_chat(self, message: str) -> str:
        """Simple non-streaming culinary chat."""
        response = await self.client.inference.chat_completion(
            model_id=self.model_id,
            messages=[
                {"role": "system", "content": self.culinary_context},
                {"role": "user", "content": message}
            ],
            sampling_params={
                "temperature": 0.7,
                "top_p": 0.95,
                "max_tokens": 512
            }
        )
        
        return response.completion_message.content
    
    async def _stream_chat(self, message: str) -> str:
        """Streaming culinary chat with real-time response."""
        full_response = ""
        
        async for chunk in self.client.inference.chat_completion(
            model_id=self.model_id,
            messages=[
                {"role": "system", "content": self.culinary_context},
                {"role": "user", "content": message}
            ],
            sampling_params={
                "temperature": 0.7,
                "top_p": 0.95,
                "max_tokens": 512
            },
            stream=True
        ):
            if chunk.delta:
                content = chunk.delta
                print(content, end="", flush=True)
                full_response += content
        
        print()  # New line after streaming
        return full_response


async def main():
    """Demo the culinary assistant."""
    print("🦙🍝 Chef Mario - Culinary Travel Assistant")
    print("=" * 50)
    print("Exploring cuisines from my travels: 🇮🇹🇩🇴🇰🇷🇫🇷🇵🇱🇨🇿")
    
    chef = CulinaryAssistant()
    
    # Test culinary queries
    culinary_questions = [
        "How do I make authentic Korean kimchi?",
        "What's the science behind perfect pasta al dente?",
        "Can you explain Dominican mangu preparation?"
    ]
    
    print("\n1. Culinary Knowledge Examples:")
    for i, question in enumerate(culinary_questions, 1):
        print(f"\n👨‍🍳 Question {i}: {question}")
        response = await chef.chat(question)
        print(f"👨‍🍳 Chef Mario: {response}")
    
    # Test streaming with recipe
    print("\n2. Streaming Recipe Example:")
    print("👨‍🍳 Chef Mario: ", end="")
    await chef.chat("Give me a quick recipe for Polish pierogi with a scientific explanation of the dough", stream=True)
    
    # Interactive culinary mode
    print("\n\n3. Interactive Culinary Mode (type 'quit' to exit):")
    print("Ask me about recipes, cooking techniques, or food from my travels!")
    while True:
        user_input = input("\n🍴 You: ").strip()
        if user_input.lower() in ['quit', 'exit', 'bye', 'arrivederci']:
            print("👨‍🍳 Chef Mario: Arrivederci! Happy cooking! 🇮🇹👨‍🍳")
            break
        
        print("👨‍🍳 Chef Mario: ", end="")
        await chef.chat(user_input, stream=True)
        print()


if __name__ == "__main__":
    asyncio.run(main())
