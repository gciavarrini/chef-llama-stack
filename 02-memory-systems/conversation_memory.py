#!/usr/bin/env python3

import os
import json
from datetime import datetime
from typing import Dict, List, Optional
from llama_stack_client import LlamaStackClient
from llama_stack_client.types import UserMessage


class CookingSessionMemory:
    def __init__(self, client: LlamaStackClient, session_id: str):
        self.client = client
        self.session_id = session_id
        self.memory_bank_id = f"cooking_session_{session_id}"
        self.conversation_history = []
        self.cooking_preferences = {}
        self.dietary_restrictions = []
        
    def create_memory_bank(self):
        try:
            self.client.memory_banks.create(
                body={
                    "name": self.memory_bank_id,
                    "config": {
                        "type": "vector",
                        "bank": {
                            "type": "in_memory_vector",
                            "embedding_model": "all-MiniLM-L6-v2",
                            "chunk_size_in_tokens": 512,
                            "overlap_size_in_tokens": 64
                        }
                    }
                }
            )
        except Exception:
            pass
    
    def store_cooking_context(self, recipe_name: str, cuisine_type: str, 
                            difficulty: str, ingredients: List[str]):
        context = {
            "timestamp": datetime.now().isoformat(),
            "recipe": recipe_name,
            "cuisine": cuisine_type,
            "difficulty": difficulty,
            "ingredients": ingredients,
            "session_id": self.session_id
        }
        
        context_text = f"""Cooking Session Context:
Recipe: {recipe_name}
Cuisine Type: {cuisine_type}
Difficulty: {difficulty}
Ingredients: {', '.join(ingredients)}
Date: {context['timestamp']}"""
        
        self.client.memory.insert(
            bank_id=self.memory_bank_id,
            documents=[{
                "document_id": f"cooking_context_{recipe_name}_{context['timestamp']}",
                "content": context_text,
                "metadata": context
            }]
        )
    
    def remember_user_preferences(self, preferences: Dict[str, str]):
        self.cooking_preferences.update(preferences)
        
        pref_text = f"""User Cooking Preferences:
Preferred cooking methods: {preferences.get('cooking_methods', 'Not specified')}
Spice tolerance: {preferences.get('spice_level', 'Medium')}
Favorite cuisines: {preferences.get('favorite_cuisines', 'Various')}
Kitchen equipment: {preferences.get('equipment', 'Standard')}
Cooking experience: {preferences.get('experience_level', 'Intermediate')}"""
        
        self.client.memory.insert(
            bank_id=self.memory_bank_id,
            documents=[{
                "document_id": f"user_preferences_{self.session_id}",
                "content": pref_text,
                "metadata": {"type": "preferences", "session_id": self.session_id}
            }]
        )
    
    def add_dietary_restrictions(self, restrictions: List[str]):
        self.dietary_restrictions.extend(restrictions)
        
        restrictions_text = f"""Dietary Restrictions and Allergies:
Restrictions: {', '.join(restrictions)}
Session: {self.session_id}
Updated: {datetime.now().isoformat()}"""
        
        self.client.memory.insert(
            bank_id=self.memory_bank_id,
            documents=[{
                "document_id": f"dietary_restrictions_{self.session_id}",
                "content": restrictions_text,
                "metadata": {"type": "dietary_restrictions", "restrictions": restrictions}
            }]
        )
    
    def recall_cooking_history(self, query: str) -> List[Dict]:
        try:
            response = self.client.memory.query(
                bank_id=self.memory_bank_id,
                query=query,
                params={"max_chunks": 5}
            )
            return response.chunks if hasattr(response, 'chunks') else []
        except Exception as e:
            print(f"Memory recall failed: {e}")
            return []
    
    def get_context_aware_recommendations(self, current_query: str) -> str:
        relevant_context = self.recall_cooking_history(current_query)
        
        context_summary = ""
        for chunk in relevant_context:
            if hasattr(chunk, 'content'):
                context_summary += f"\n{chunk.content[:200]}..."
        
        enhanced_prompt = f"""Based on our previous cooking conversations and your preferences:
{context_summary}

Current question: {current_query}

Please provide a personalized cooking recommendation that takes into account our conversation history and your stated preferences."""
        
        return enhanced_prompt


class CulinaryConversationManager:
    def __init__(self, client: LlamaStackClient):
        self.client = client
        self.active_sessions = {}
        
    def start_cooking_session(self, user_id: str) -> CookingSessionMemory:
        session_id = f"{user_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        session = CookingSessionMemory(self.client, session_id)
        session.create_memory_bank()
        self.active_sessions[session_id] = session
        return session
    
    def get_session(self, session_id: str) -> Optional[CookingSessionMemory]:
        return self.active_sessions.get(session_id)
    
    def chat_with_memory(self, session_id: str, user_message: str) -> str:
        session = self.get_session(session_id)
        if not session:
            return "Session not found. Please start a new cooking session."
        
        enhanced_prompt = session.get_context_aware_recommendations(user_message)
        
        messages = [
            UserMessage(content=enhanced_prompt, role="user")
        ]
        
        response = self.client.inference.chat_completion(
            model_id="Llama3.2-3B-Instruct",
            messages=messages,
            sampling_params={"temperature": 0.7, "top_p": 0.9}
        )
        
        return response.completion_message.content


def demonstrate_cooking_memory():
    if not os.getenv("LLAMA_STACK_API_URL"):
        print("Please set LLAMA_STACK_API_URL environment variable")
        return
        
    client = LlamaStackClient(base_url=os.getenv("LLAMA_STACK_API_URL"))
    manager = CulinaryConversationManager(client)
    
    session = manager.start_cooking_session("chef_maria")
    
    session.remember_user_preferences({
        "cooking_methods": "grilling, roasting",
        "spice_level": "high",
        "favorite_cuisines": "Mediterranean, Mexican",
        "experience_level": "advanced"
    })
    
    session.add_dietary_restrictions(["gluten-free", "low-sodium"])
    
    session.store_cooking_context(
        recipe_name="Grilled Mediterranean Chicken",
        cuisine_type="Mediterranean",
        difficulty="medium",
        ingredients=["chicken breast", "olive oil", "oregano", "lemon", "garlic"]
    )
    
    print("Cooking session memory initialized successfully!")
    
    user_query = "I want to cook something similar to what we made last time but with fish instead"
    response = manager.chat_with_memory(session.session_id, user_query)
    print(f"\nChef Mario: {response}")


if __name__ == "__main__":
    demonstrate_cooking_memory()
