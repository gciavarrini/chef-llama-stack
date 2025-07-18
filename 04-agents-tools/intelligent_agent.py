#!/usr/bin/env python3
"""
Culinary Intelligence Agent with Llama Stack
===========================================

Demonstrates building AI culinary agents with cooking tools using Llama Stack.
Based on travels to Dominican Republic, South Korea, Bretagne, Poland, and Czech Republic.

Learn how to:
- Create specialized culinary agents
- Integrate cooking tools and converters
- Handle recipe scaling and nutritional analysis
"""

import asyncio
import json
import requests
from typing import Dict, List, Any, Optional, Callable
from dataclasses import dataclass
from datetime import datetime
from llama_stack_client import LlamaStackClient


@dataclass
class Tool:
    """Represents a tool that an agent can use."""
    name: str
    description: str
    parameters: Dict[str, Any]
    function: Callable


class ToolRegistry:
    """Registry for managing agent tools."""
    
    def __init__(self):
        """Initialize tool registry."""
        self.tools: Dict[str, Tool] = {}
        self._register_default_tools()
    
    def register_tool(self, tool: Tool):
        """Register a new tool."""
        self.tools[tool.name] = tool
    
    def get_tool(self, name: str) -> Optional[Tool]:
        """Get a tool by name."""
        return self.tools.get(name)
    
    def list_tools(self) -> List[str]:
        """List all available tools."""
        return list(self.tools.keys())
    
    def get_tools_schema(self) -> List[Dict[str, Any]]:
        """Get OpenAI-compatible tools schema."""
        schema = []
        for tool in self.tools.values():
            schema.append({
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters
                }
            })
        return schema
    
    def _register_default_tools(self):
        """Register default culinary tools."""
        # Recipe scaler tool
        self.register_tool(Tool(
            name="recipe_scaler",
            description="Scale recipe ingredients up or down based on servings",
            parameters={
                "type": "object",
                "properties": {
                    "original_servings": {
                        "type": "integer",
                        "description": "Original number of servings"
                    },
                    "new_servings": {
                        "type": "integer", 
                        "description": "Desired number of servings"
                    },
                    "ingredients": {
                        "type": "string",
                        "description": "List of ingredients with quantities (e.g., '2 cups flour, 1 tsp salt')"
                    }
                },
                "required": ["original_servings", "new_servings", "ingredients"]
            },
            function=self._recipe_scaler
        ))
        
        # Unit converter tool
        self.register_tool(Tool(
            name="cooking_converter",
            description="Convert between cooking units (cups, grams, tablespoons, etc.)",
            parameters={
                "type": "object",
                "properties": {
                    "amount": {
                        "type": "number",
                        "description": "Amount to convert"
                    },
                    "from_unit": {
                        "type": "string",
                        "description": "Original unit (e.g., 'cups', 'tbsp', 'grams')"
                    },
                    "to_unit": {
                        "type": "string",
                        "description": "Target unit"
                    },
                    "ingredient": {
                        "type": "string",
                        "description": "Ingredient type for density-based conversions"
                    }
                },
                "required": ["amount", "from_unit", "to_unit"]
            },
            function=self._cooking_converter
        ))
        
        # Calculator tool
        self.register_tool(Tool(
            name="calculator",
            description="Perform basic mathematical calculations for cooking ratios",
            parameters={
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Mathematical expression to evaluate (e.g., '2 + 3 * 4')"
                    }
                },
                "required": ["expression"]
            },
            function=self._calculator
        ))
        
        # Nutritional analyzer tool
        self.register_tool(Tool(
            name="nutrition_analyzer",
            description="Analyze nutritional content of ingredients and recipes",
            parameters={
                "type": "object",
                "properties": {
                    "ingredients": {
                        "type": "string",
                        "description": "List of ingredients with quantities"
                    },
                    "analysis_type": {
                        "type": "string",
                        "enum": ["calories", "macros", "full"],
                        "description": "Type of nutritional analysis"
                    }
                },
                "required": ["ingredients"]
            },
            function=self._nutrition_analyzer
        ))
        
        # Food pairing tool
        self.register_tool(Tool(
            name="food_pairing",
            description="Suggest food and wine pairings based on cuisine type",
            parameters={
                "type": "object",
                "properties": {
                    "dish": {
                        "type": "string",
                        "description": "Main dish or cuisine"
                    },
                    "cuisine_type": {
                        "type": "string",
                        "enum": ["italian", "korean", "dominican", "polish", "czech", "breton"],
                        "description": "Type of cuisine"
                    }
                },
                "required": ["dish"]
            },
            function=self._food_pairing
        ))
        
        # File operations tool
        self.register_tool(Tool(
            name="file_operations",
            description="Read, write, or list files",
            parameters={
                "type": "object",
                "properties": {
                    "operation": {
                        "type": "string",
                        "enum": ["read", "write", "list"],
                        "description": "File operation to perform"
                    },
                    "path": {
                        "type": "string",
                        "description": "File or directory path"
                    },
                    "content": {
                        "type": "string",
                        "description": "Content to write (for write operation)"
                    }
                },
                "required": ["operation", "path"]
            },
            function=self._file_operations
        ))
    
    def _recipe_scaler(self, original_servings: int, new_servings: int, ingredients: str) -> Dict[str, Any]:
        """Scale recipe ingredients."""
        try:
            scale_factor = new_servings / original_servings
            
            # Parse ingredients (simplified parsing)
            scaled_ingredients = []
            for line in ingredients.split(','):
                line = line.strip()
                # Extract number from beginning of line
                parts = line.split()
                if parts and parts[0].replace('.', '').isdigit():
                    amount = float(parts[0])
                    scaled_amount = amount * scale_factor
                    rest = ' '.join(parts[1:])
                    scaled_ingredients.append(f"{scaled_amount:.2f} {rest}")
                else:
                    scaled_ingredients.append(line)
            
            return {
                "original_servings": original_servings,
                "new_servings": new_servings,
                "scale_factor": scale_factor,
                "scaled_ingredients": scaled_ingredients
            }
        except Exception as e:
            return {"error": str(e)}
    
    def _cooking_converter(self, amount: float, from_unit: str, to_unit: str, ingredient: str = "water") -> Dict[str, Any]:
        """Convert cooking units."""
        try:
            # Simplified conversion table
            conversions = {
                ("cups", "ml"): 236.588,
                ("cups", "grams"): 240 if ingredient == "flour" else 200,  # Approximate
                ("tbsp", "ml"): 14.787,
                ("tsp", "ml"): 4.929,
                ("oz", "grams"): 28.35,
                ("lb", "grams"): 453.6,
                ("ml", "cups"): 1/236.588,
                ("grams", "cups"): 1/240 if ingredient == "flour" else 1/200,
            }
            
            key = (from_unit.lower(), to_unit.lower())
            if key in conversions:
                converted_amount = amount * conversions[key]
            else:
                # Try reverse conversion
                reverse_key = (to_unit.lower(), from_unit.lower())
                if reverse_key in conversions:
                    converted_amount = amount / conversions[reverse_key]
                else:
                    return {"error": f"Conversion from {from_unit} to {to_unit} not supported"}
            
            return {
                "original": f"{amount} {from_unit}",
                "converted": f"{converted_amount:.2f} {to_unit}",
                "ingredient": ingredient
            }
        except Exception as e:
            return {"error": str(e)}
    
    def _nutrition_analyzer(self, ingredients: str, analysis_type: str = "calories") -> Dict[str, Any]:
        """Analyze nutritional content (mock implementation)."""
        # Mock nutritional analysis
        mock_nutrition = {
            "calories": 350,
            "protein": "25g",
            "carbs": "45g", 
            "fat": "12g",
            "fiber": "8g",
            "sodium": "650mg"
        }
        
        if analysis_type == "calories":
            return {"calories_per_serving": mock_nutrition["calories"]}
        elif analysis_type == "macros":
            return {
                "calories": mock_nutrition["calories"],
                "protein": mock_nutrition["protein"],
                "carbs": mock_nutrition["carbs"],
                "fat": mock_nutrition["fat"]
            }
        else:  # full analysis
            return mock_nutrition
    
    def _food_pairing(self, dish: str, cuisine_type: str = "italian") -> Dict[str, Any]:
        """Suggest food pairings based on cuisine."""
        pairings = {
            "italian": {
                "wine": "Chianti Classico, Pinot Grigio, or Barolo",
                "sides": "Bruschetta, Antipasto, Risotto",
                "herbs": "Basil, Oregano, Rosemary"
            },
            "korean": {
                "drink": "Soju, Korean rice wine, or Green tea",
                "sides": "Kimchi, Pickled vegetables, Korean pancakes",
                "flavors": "Gochujang, Sesame oil, Garlic"
            },
            "dominican": {
                "drink": "Mamajuana, Presidente beer, or Tropical juices",
                "sides": "Tostones, Yuca frita, Rice and beans",
                "spices": "Adobo, Sofrito, Cilantro"
            },
            "polish": {
                "drink": "Polish vodka, Beer, or Kompot",
                "sides": "Sauerkraut, Polish bread, Cucumber salad",
                "flavors": "Dill, Caraway seeds, Marjoram"
            },
            "czech": {
                "drink": "Czech beer (Pilsner), Wine, or Becherovka",
                "sides": "Bread dumplings, Sauerkraut, Potato salad",
                "herbs": "Caraway, Bay leaves, Paprika"
            },
            "breton": {
                "drink": "Cider, Muscadet wine, or Calvados",
                "sides": "Buckwheat galettes, Oysters, Salted butter",
                "specialties": "Kouign-amann, Crêpes, Seafood"
            }
        }
        
        return {
            "dish": dish,
            "cuisine": cuisine_type,
            "pairings": pairings.get(cuisine_type, pairings["italian"])
        }
    
    def _calculator(self, expression: str) -> Dict[str, Any]:
        """Calculate mathematical expressions."""
        try:
            # Safe evaluation of mathematical expressions
            allowed_chars = set('0123456789+-*/.() ')
            if all(c in allowed_chars for c in expression):
                result = eval(expression)
                return {"result": result, "expression": expression}
            else:
                return {"error": "Invalid characters in expression"}
        except Exception as e:
            return {"error": str(e)}
    
    def _get_weather(self, location: str) -> Dict[str, Any]:
        """Get weather information (mock implementation)."""
        # In a real implementation, you'd call a weather API
        mock_weather = {
            "location": location,
            "temperature": "22°C",
            "condition": "Partly cloudy",
            "humidity": "65%",
            "wind": "10 km/h",
            "timestamp": datetime.now().isoformat()
        }
        return mock_weather
    
    def _web_search(self, query: str, num_results: int = 5) -> Dict[str, Any]:
        """Search the web (mock implementation)."""
        # In a real implementation, you'd call a search API
        mock_results = [
            {
                "title": f"Result {i+1} for '{query}'",
                "url": f"https://example.com/result{i+1}",
                "snippet": f"This is a mock search result {i+1} for the query '{query}'"
            }
            for i in range(min(num_results, 5))
        ]
        return {
            "query": query,
            "results": mock_results,
            "total_results": len(mock_results)
        }
    
    def _file_operations(self, operation: str, path: str, content: str = None) -> Dict[str, Any]:
        """Handle file operations."""
        try:
            if operation == "read":
                with open(path, 'r') as f:
                    return {"content": f.read(), "path": path}
            elif operation == "write":
                if content is None:
                    return {"error": "Content required for write operation"}
                with open(path, 'w') as f:
                    f.write(content)
                return {"success": True, "path": path, "bytes_written": len(content)}
            elif operation == "list":
                import os
                if os.path.isdir(path):
                    files = os.listdir(path)
                    return {"files": files, "path": path, "count": len(files)}
                else:
                    return {"error": "Path is not a directory"}
            else:
                return {"error": f"Unknown operation: {operation}"}
        except Exception as e:
            return {"error": str(e)}


class CulinaryAgent:
    """AI culinary agent with cooking tool integration."""
    
    def __init__(self, base_url: str = "http://localhost:5001", agent_name: str = "Chef Mario"):
        """Initialize the culinary agent."""
        self.client = LlamaStackClient(base_url=base_url)
        self.model_id = "meta-llama/Llama-3.2-3B-Instruct"
        self.agent_name = agent_name
        self.tool_registry = ToolRegistry()
        self.conversation_history: List[Dict[str, Any]] = []
        
        # Culinary agent system prompt
        self.system_prompt = f"""You are {agent_name}, an expert culinary AI agent created by an Italian software engineer who loves traveling and exploring global cuisines. You have specialized tools and deep knowledge of:

🇮🇹 Italian regional cuisines - pasta science, fermentation, traditional techniques
🇩🇴 Dominican cuisine - mangu, pollo guisado, tropical ingredients  
🇰🇷 Korean cuisine - kimchi fermentation, bulgogi, banchan preparation
🇫🇷 Breton cuisine - crêpes, kouign-amann, seafood techniques, quality butter
🇵🇱 Polish cuisine - pierogi making, bigos, traditional preservation
🇨🇿 Czech cuisine - goulash, svíčková, beer pairing, Central European methods

You have access to these culinary tools:

Available tools:
{self._format_tools_description()}

When you need to use a tool, respond with a JSON object in this format:
{{"tool_call": {{"name": "tool_name", "parameters": {{"param1": "value1"}}}}}}

Always explain what you're doing and why you're using a specific tool.
After receiving tool results, interpret them and provide a helpful response to the user.
"""
    
    def _format_tools_description(self) -> str:
        """Format tools description for the system prompt."""
        descriptions = []
        for tool in self.tool_registry.tools.values():
            descriptions.append(f"- {tool.name}: {tool.description}")
        return "\n".join(descriptions)
    
    async def process_message(self, user_message: str) -> str:
        """Process user message and handle tool calls."""
        # Add user message to history
        self.conversation_history.append({"role": "user", "content": user_message})
        
        # Get initial response from model
        response = await self._get_model_response()
        
        # Check if response contains tool call
        tool_call = self._extract_tool_call(response)
        
        if tool_call:
            # Execute tool
            tool_result = await self._execute_tool(tool_call)
            
            # Add tool result to context and get final response
            tool_context = f"Tool '{tool_call['name']}' returned: {json.dumps(tool_result)}"
            self.conversation_history.append({"role": "assistant", "content": tool_context})
            
            # Get final response incorporating tool result
            final_response = await self._get_model_response()
            self.conversation_history.append({"role": "assistant", "content": final_response})
            
            return final_response
        else:
            # No tool call needed
            self.conversation_history.append({"role": "assistant", "content": response})
            return response
    
    async def _get_model_response(self) -> str:
        """Get response from the language model."""
        messages = [{"role": "system", "content": self.system_prompt}]
        messages.extend(self.conversation_history)
        
        try:
            response = await self.client.inference.chat_completion(
                model_id=self.model_id,
                messages=messages,
                sampling_params={
                    "temperature": 0.7,
                    "top_p": 0.95,
                    "max_tokens": 512
                }
            )
            return response.completion_message.content
        except Exception as e:
            return f"Error generating response: {str(e)}"
    
    def _extract_tool_call(self, response: str) -> Optional[Dict[str, Any]]:
        """Extract tool call from model response."""
        try:
            # Look for JSON tool call in response
            if "tool_call" in response:
                # Try to extract JSON
                start = response.find("{")
                end = response.rfind("}") + 1
                if start >= 0 and end > start:
                    json_str = response[start:end]
                    parsed = json.loads(json_str)
                    if "tool_call" in parsed:
                        return parsed["tool_call"]
            return None
        except (json.JSONDecodeError, KeyError):
            return None
    
    async def _execute_tool(self, tool_call: Dict[str, Any]) -> Dict[str, Any]:
        """Execute a tool call."""
        tool_name = tool_call.get("name")
        parameters = tool_call.get("parameters", {})
        
        tool = self.tool_registry.get_tool(tool_name)
        if not tool:
            return {"error": f"Unknown tool: {tool_name}"}
        
        try:
            result = tool.function(**parameters)
            return result
        except Exception as e:
            return {"error": f"Tool execution failed: {str(e)}"}
    
    def add_custom_tool(self, tool: Tool):
        """Add a custom tool to the agent."""
        self.tool_registry.register_tool(tool)
        # Update system prompt with new tool
        self.system_prompt = f"""You are {self.agent_name}, an intelligent AI agent with access to various tools.

Available tools:
{self._format_tools_description()}

When you need to use a tool, respond with a JSON object in this format:
{{"tool_call": {{"name": "tool_name", "parameters": {{"param1": "value1"}}}}}}

Always explain what you're doing and why you're using a specific tool.
After receiving tool results, interpret them and provide a helpful response to the user.
"""


async def demo_culinary_agent():
    """Demonstrate culinary agent capabilities."""
    print("🦙🍝 Llama Stack Culinary Agent Demo")
    print("=" * 50)
    print("Exploring cuisines from: 🇮🇹🇩🇴🇰🇷🇫🇷🇵🇱🇨🇿")
    
    chef = CulinaryAgent(agent_name="Chef Mario")
    
    # Culinary test scenarios
    culinary_scenarios = [
        "I have a recipe for 4 people that calls for 2 cups flour, 1 tsp salt, 3 eggs. Can you scale it for 8 people?",
        "Convert 1.5 cups of flour to grams",
        "What should I pair with Korean bulgogi?",
        "Analyze the nutrition in 200g chicken breast, 1 cup rice, 1 tbsp olive oil",
        "What cooking tools do you have available?"
    ]
    
    print(f"\n👨‍🍳 {chef.agent_name} is ready to cook!")
    print("Available culinary tools:", ", ".join(chef.tool_registry.list_tools()))
    
    for i, scenario in enumerate(culinary_scenarios, 1):
        print(f"\n{i}. Culinary Challenge: {scenario}")
        print("=" * 60)
        
        response = await chef.process_message(scenario)
        print(f"👨‍🍳 {chef.agent_name}: {response}")
    
    # Demonstrate custom culinary tool
    print("\n6. Adding Custom Fermentation Timer:")
    
    def fermentation_timer(process: str, temperature: int = 20):
        """Calculate fermentation time based on temperature."""
        base_times = {
            "kimchi": 72,  # hours at 20°C
            "sourdough": 24,
            "wine": 168,  # 1 week
            "kombucha": 168
        }
        
        base_time = base_times.get(process.lower(), 48)
        # Adjust for temperature (simplified)
        adjusted_time = base_time * (20 / temperature) if temperature > 0 else base_time
        
        return {
            "process": process,
            "temperature": f"{temperature}°C",
            "estimated_time": f"{adjusted_time:.1f} hours",
            "recommendation": f"Check {process} fermentation after {adjusted_time:.1f} hours"
        }
    
    fermentation_tool = Tool(
        name="fermentation_timer",
        description="Calculate fermentation times based on temperature and process",
        parameters={
            "type": "object",
            "properties": {
                "process": {"type": "string", "description": "Fermentation process (kimchi, sourdough, etc.)"},
                "temperature": {"type": "integer", "description": "Temperature in Celsius"}
            },
            "required": ["process"]
        },
        function=fermentation_timer
    )
    
    chef.add_custom_tool(fermentation_tool)
    print("Added custom 'fermentation_timer' tool")
    
    fermentation_response = await chef.process_message("How long should I ferment kimchi at 25°C?")
    print(f"👨‍🍳 {chef.agent_name}: {fermentation_response}")


if __name__ == "__main__":
    asyncio.run(demo_culinary_agent())
