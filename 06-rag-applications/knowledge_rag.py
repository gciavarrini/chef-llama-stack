#!/usr/bin/env python3
"""
RAG (Retrieval-Augmented Generation) with Llama Stack
====================================================

Demonstrates building knowledge-enhanced applications using RAG.
Learn how to:
- Set up vector databases
- Implement document retrieval
- Combine retrieval with generation
- Build knowledge-aware chatbots
"""

import asyncio
import json
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime
from llama_stack_client import LlamaStackClient


@dataclass
class Document:
    """Represents a document in the knowledge base."""
    id: str
    content: str
    metadata: Dict[str, Any]
    embedding: Optional[List[float]] = None


@dataclass
class RetrievalResult:
    """Result from document retrieval."""
    document: Document
    score: float
    relevance: str = ""


class MockVectorStore:
    """Mock vector store for demonstration (replace with real vector DB)."""
    
    def __init__(self):
        """Initialize mock vector store."""
        self.documents: Dict[str, Document] = {}
        self.embeddings: Dict[str, List[float]] = {}
    
    def add_document(self, document: Document):
        """Add document to vector store."""
        self.documents[document.id] = document
        if document.embedding:
            self.embeddings[document.id] = document.embedding
    
    def similarity_search(self, query_embedding: List[float], top_k: int = 5) -> List[RetrievalResult]:
        """Perform similarity search (mock implementation)."""
        results = []
        
        for doc_id, doc_embedding in self.embeddings.items():
            # Calculate cosine similarity (simplified)
            similarity = self._cosine_similarity(query_embedding, doc_embedding)
            
            document = self.documents[doc_id]
            result = RetrievalResult(
                document=document,
                score=similarity,
                relevance="high" if similarity > 0.8 else "medium" if similarity > 0.6 else "low"
            )
            results.append(result)
        
        # Sort by score and return top_k
        results.sort(key=lambda x: x.score, reverse=True)
        return results[:top_k]
    
    def _cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """Calculate cosine similarity between two vectors."""
        # Simplified mock calculation
        return np.random.uniform(0.3, 0.95)  # Random similarity for demo


class RAGSystem:
    """Retrieval-Augmented Generation system."""
    
    def __init__(self, base_url: str = "http://localhost:5001"):
        """Initialize RAG system."""
        self.client = LlamaStackClient(base_url=base_url)
        self.model_id = "meta-llama/Llama-3.2-3B-Instruct"
        self.embedding_model = "sentence-transformers/all-MiniLM-L6-v2"
        self.vector_store = MockVectorStore()
        self.knowledge_base = {}
        
    async def add_knowledge_source(self, source_name: str, documents: List[str], metadata: Dict[str, Any] = None):
        """Add documents to the knowledge base."""
        print(f"📚 Adding {len(documents)} documents to knowledge base: {source_name}")
        
        for i, content in enumerate(documents):
            doc_id = f"{source_name}_{i}"
            
            # Generate embedding (mock)
            embedding = await self._generate_embedding(content)
            
            # Create document
            document = Document(
                id=doc_id,
                content=content,
                metadata={
                    "source": source_name,
                    "index": i,
                    "timestamp": datetime.now().isoformat(),
                    **(metadata or {})
                },
                embedding=embedding
            )
            
            # Add to vector store
            self.vector_store.add_document(document)
            self.knowledge_base[doc_id] = document
        
        print(f"✅ Added {len(documents)} documents from {source_name}")
    
    async def _generate_embedding(self, text: str) -> List[float]:
        """Generate embedding for text (mock implementation)."""
        # In a real implementation, you'd use an embedding model
        # For demo, return random embedding
        return np.random.random(384).tolist()
    
    async def retrieve_relevant_docs(self, query: str, top_k: int = 3) -> List[RetrievalResult]:
        """Retrieve relevant documents for a query."""
        # Generate query embedding
        query_embedding = await self._generate_embedding(query)
        
        # Search vector store
        results = self.vector_store.similarity_search(query_embedding, top_k)
        
        print(f"🔍 Retrieved {len(results)} relevant documents for query: '{query}'")
        for i, result in enumerate(results, 1):
            print(f"   {i}. {result.document.metadata.get('source', 'Unknown')} "
                  f"(score: {result.score:.3f}, relevance: {result.relevance})")
        
        return results
    
    async def generate_answer(self, query: str, retrieved_docs: List[RetrievalResult]) -> str:
        """Generate answer using retrieved documents."""
        # Prepare context from retrieved documents
        context_parts = []
        for i, result in enumerate(retrieved_docs, 1):
            context_parts.append(f"Document {i}:\n{result.document.content}")
        
        context = "\n\n".join(context_parts)
        
        # Create RAG prompt
        rag_prompt = f"""Based on the following documents, please answer the user's question. If the information is not available in the documents, say so clearly.

Context Documents:
{context}

User Question: {query}

Answer:"""
        
        try:
            response = await self.client.inference.chat_completion(
                model_id=self.model_id,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a helpful assistant that answers questions based on provided context documents. Always cite your sources when possible."
                    },
                    {"role": "user", "content": rag_prompt}
                ],
                sampling_params={
                    "temperature": 0.3,  # Lower temperature for factual responses
                    "top_p": 0.9,
                    "max_tokens": 512
                }
            )
            
            return response.completion_message.content
            
        except Exception as e:
            return f"Error generating answer: {str(e)}"
    
    async def rag_query(self, query: str, top_k: int = 3) -> Dict[str, Any]:
        """Perform end-to-end RAG query."""
        # Retrieve relevant documents
        retrieved_docs = await self.retrieve_relevant_docs(query, top_k)
        
        # Generate answer
        answer = await self.generate_answer(query, retrieved_docs)
        
        # Prepare response
        sources = []
        for result in retrieved_docs:
            sources.append({
                "id": result.document.id,
                "source": result.document.metadata.get("source", "Unknown"),
                "score": result.score,
                "relevance": result.relevance,
                "preview": result.document.content[:200] + "..." if len(result.document.content) > 200 else result.document.content
            })
        
        return {
            "query": query,
            "answer": answer,
            "sources": sources,
            "num_sources": len(sources),
            "timestamp": datetime.now().isoformat()
        }


class KnowledgeBot:
    """Knowledge-aware chatbot using RAG."""
    
    def __init__(self, base_url: str = "http://localhost:5001"):
        """Initialize knowledge bot."""
        self.rag_system = RAGSystem(base_url)
        self.conversation_history: List[Dict[str, Any]] = []
    
    async def setup_knowledge_base(self):
        """Set up the culinary knowledge base with travel experiences."""
        # Italian Cuisine Knowledge (Home Base)
        italian_docs = [
            "Italian pasta science: Al dente means 'to the tooth' and occurs when pasta proteins coagulate at exactly 60-65°C. The starch granules swell but don't burst completely, creating the perfect texture. Different shapes require different cooking times due to surface area ratios.",
            "Regional Italian fermentation: Parmigiano-Reggiano requires 24-month aging minimum. The calcium lactate crystals that form during aging create the characteristic crunch. The process uses only milk, salt, and rennet - no additives.",
            "Italian bread-making: Pane pugliese uses a natural madre (sourdough starter) that's been maintained for generations. The long fermentation develops complex flavors through lactic acid bacteria converting starches to acids.",
            "Northern vs Southern Italian cooking: Northern Italy uses more butter, cream, and rice due to cooler climate and Po Valley agriculture. Southern Italy relies on olive oil, tomatoes, and wheat due to Mediterranean climate."
        ]
        
        # Dominican Republic Culinary Knowledge
        dominican_docs = [
            "Dominican mangu: Made from green plantains mashed with garlic, onions, and olive oil. The plantains should be cooked until fork-tender but not mushy. Traditional accompaniment is queso frito (fried cheese) and salami.",
            "Tres golpes: The classic Dominican breakfast combining mangu, fried cheese, fried salami, and sometimes eggs. The contrast of textures - creamy mangu, crispy cheese, salty salami - creates a balanced meal.",
            "Dominican sofrito: Base sauce made from cilantro, garlic, onions, and bell peppers. Unlike Spanish sofrito, it's green and fresh. Used as foundation for rice, beans, and meat dishes.",
            "Pollo guisado technique: Chicken is marinated in sour orange (naranja agria), garlic, and oregano, then braised with sofrito. The citric acid breaks down proteins for tender meat."
        ]
        
        # Korean Cuisine Knowledge
        korean_docs = [
            "Kimchi fermentation science: Lactobacillus bacteria convert cabbage sugars to lactic acid at 3-5°C over 3-4 weeks. Salt concentration of 2-3% creates anaerobic environment. Gochugaru (Korean chili) contains capsaicin which has antimicrobial properties.",
            "Korean bulgogi preparation: Thin-sliced beef (2-3mm) marinated in soy sauce, pear, garlic, and sesame oil. Pear enzymes break down proteins for tenderness. High-heat cooking (200°C+) creates Maillard reaction for caramelization.",
            "Banchan philosophy: Small side dishes provide nutritional balance and palate variety. Fermented vegetables supply probiotics, while pickled items aid digestion of rich main dishes.",
            "Korean rice technique: Short-grain rice washed until water runs clear removes excess starch. 1.2:1 water ratio with 10-minute rest after cooking allows steam to finish cooking process evenly."
        ]
        
        # Breton Cuisine Knowledge
        breton_docs = [
            "Breton butter science: Unsalted butter from Guerande sea salt region. High fat content (82%+) and crystalline structure creates superior texture for pastry. Salt crystals are hand-harvested and contain trace minerals.",
            "Kouign-amann technique: Laminated dough with butter and sugar. Each fold creates layers - 6 folds create 729 layers. Sugar caramelizes during baking creating crispy exterior while butter creates flaky interior.",
            "Breton galettes: Buckwheat flour creates nutty flavor and gluten-free option. Batter should rest 2+ hours for flour hydration. Cooked on billig (cast iron pan) at medium heat for even browning.",
            "Breton seafood techniques: Oysters from Cancale are finished in flat oyster parks (claires). The algae and minerals create unique mineral taste. Best consumed October-March when spawning season ends."
        ]
        
        # Polish Cuisine Knowledge  
        polish_docs = [
            "Pierogi dough science: Hot water dough (pasta frolla) creates pliable texture. Boiling water gelatinizes starch immediately, creating elasticity. Oil prevents gluten development for tender dough that won't tear.",
            "Polish fermentation: Zurek (sour rye soup) starts with rye starter fermented 5-7 days. Wild yeasts and bacteria create tangy flavor. Served with kielbasa and hard-boiled eggs for protein balance.",
            "Bigos preparation: Hunter's stew combines fresh and sauerkraut cabbage with multiple meats. Long cooking (3+ hours) allows flavors to meld. Cabbage enzymes break down tough meat fibers.",
            "Polish bread traditions: Dark rye bread uses sourdough starter and caraway seeds. Dense texture from rye's lower gluten content. Malt extract adds dark color and slight sweetness."
        ]
        
        # Czech Cuisine Knowledge
        czech_docs = [
            "Czech goulash technique: Different from Hungarian - uses beef chuck roasted with onions until caramelized. Paprika added at end to prevent burning. Served with bread dumplings (knedlíky) that absorb sauce.",
            "Svíčková preparation: Beef sirloin roasted with root vegetables, then sliced thin. Cream sauce made from cooking liquid with root vegetables pureed for body. Garnished with cranberries and whipped cream.",
            "Czech beer science: Pilsner originated in Plzen with soft water and Saaz hops. Decoction mashing creates complex malt flavors. Bottom fermentation at cold temperatures creates clean taste.",
            "Bread dumpling technique: Day-old bread cubes mixed with flour, milk, and eggs. Steamed in cylindrical molds for 20 minutes. Sliced with string (not knife) to maintain texture."
        ]
        
        # Add knowledge sources
        await self.rag_system.add_knowledge_source("Italian_Cuisine", italian_docs, {"category": "italian", "country": "🇮🇹"})
        await self.rag_system.add_knowledge_source("Dominican_Cuisine", dominican_docs, {"category": "dominican", "country": "🇩🇴"})
        await self.rag_system.add_knowledge_source("Korean_Cuisine", korean_docs, {"category": "korean", "country": "🇰🇷"})
        await self.rag_system.add_knowledge_source("Breton_Cuisine", breton_docs, {"category": "breton", "country": "🇫🇷"})
        await self.rag_system.add_knowledge_source("Polish_Cuisine", polish_docs, {"category": "polish", "country": "🇵🇱"}) 
        await self.rag_system.add_knowledge_source("Czech_Cuisine", czech_docs, {"category": "czech", "country": "🇨🇿"})
        
        print("🧠 Knowledge base setup complete!")
    
    async def chat(self, user_message: str) -> Dict[str, Any]:
        """Chat with knowledge-aware responses."""
        # Perform RAG query
        rag_response = await self.rag_system.rag_query(user_message)
        
        # Add to conversation history
        self.conversation_history.append({
            "user": user_message,
            "assistant": rag_response["answer"],
            "sources": rag_response["sources"],
            "timestamp": rag_response["timestamp"]
        })
        
        return rag_response
    
    def get_conversation_summary(self) -> Dict[str, Any]:
        """Get conversation summary with source statistics."""
        if not self.conversation_history:
            return {"total_messages": 0}
        
        total_sources = sum(len(turn["sources"]) for turn in self.conversation_history)
        source_categories = {}
        
        for turn in self.conversation_history:
            for source in turn["sources"]:
                category = source.get("source", "unknown")
                source_categories[category] = source_categories.get(category, 0) + 1
        
        return {
            "total_messages": len(self.conversation_history),
            "total_sources_cited": total_sources,
            "avg_sources_per_message": total_sources / len(self.conversation_history),
            "source_breakdown": source_categories,
            "first_message": self.conversation_history[0]["timestamp"],
            "last_message": self.conversation_history[-1]["timestamp"]
        }


async def demo_rag_system():
    """Demonstrate culinary RAG system capabilities."""
    print("🦙🍝 Culinary Travel Intelligence RAG Demo")
    print("=" * 50)
    print("Exploring cuisines from my travels: 🇮🇹🇩🇴🇰🇷🇫🇷🇵🇱🇨🇿")
    
    # Initialize culinary knowledge bot
    culinary_bot = KnowledgeBot()
    
    # Setup culinary knowledge base
    print("\n1. Setting up Culinary Knowledge Base:")
    await culinary_bot.setup_knowledge_base()
    
    # Culinary test queries
    culinary_queries = [
        "How do I make perfect al dente pasta?",
        "What's the science behind kimchi fermentation?",
        "How should I prepare Dominican mangu?",
        "What's the technique for making Breton kouign-amann?",
        "How do I make authentic Polish pierogi dough?"
    ]
    
    print("\n2. Testing Culinary RAG Queries:")
    print("=" * 50)
    
    for i, query in enumerate(culinary_queries, 1):
        print(f"\n🔍 Culinary Query {i}: {query}")
        print("-" * 70)
        
        response = await culinary_bot.chat(query)
        
        print(f"👨‍🍳 Chef's Answer: {response['answer']}")
        print(f"\n📚 Culinary Sources ({response['num_sources']}):")
        
        for j, source in enumerate(response['sources'], 1):
            country_flag = source.get('country', '🌍')
            print(f"   {j}. {country_flag} {source['source']} (relevance: {source['score']:.3f})")
            print(f"      Technique: {source['preview']}")
    
    # Show culinary conversation summary
    print("\n3. Culinary Knowledge Analysis:")
    summary = culinary_bot.get_conversation_summary()
    
    print(f"📊 Culinary Statistics:")
    for key, value in summary.items():
        if key != "source_breakdown":
            print(f"   • {key}: {value}")
    
    print(f"\n🌍 Cuisine Coverage:")
    cuisine_flags = {
        "Italian_Cuisine": "🇮🇹 Italian techniques",
        "Korean_Cuisine": "🇰🇷 Korean methods", 
        "Dominican_Cuisine": "🇩🇴 Dominican recipes",
        "Breton_Cuisine": "🇫🇷 Breton traditions",
        "Polish_Cuisine": "🇵🇱 Polish classics",
        "Czech_Cuisine": "🇨🇿 Czech specialties"
    }
    
    for source, count in summary.get("source_breakdown", {}).items():
        cuisine_name = cuisine_flags.get(source, f"🌍 {source}")
        print(f"   • {cuisine_name}: {count} references")


if __name__ == "__main__":
    asyncio.run(demo_rag_system())
