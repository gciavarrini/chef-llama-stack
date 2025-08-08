#!/usr/bin/env python3

import os
import re
from typing import Dict, List, Tuple, Optional
from llama_stack_client import LlamaStackClient
from llama_stack_client.types import UserMessage


class FoodSafetyShield:
    def __init__(self, client: LlamaStackClient):
        self.client = client
        self.dangerous_combinations = {
            "raw_meat_dairy": ["raw chicken", "raw beef", "unpasteurized milk", "raw eggs"],
            "allergen_cross_contamination": ["nuts", "shellfish", "eggs", "dairy"],
            "toxic_foods": ["raw kidney beans", "green potatoes", "rhubarb leaves", "raw elderberries"]
        }
        
        self.temperature_guidelines = {
            "chicken": 165,
            "beef": 145,
            "pork": 145,
            "fish": 145,
            "eggs": 160
        }
        
        self.dietary_restrictions_db = {
            "gluten_free": ["wheat", "barley", "rye", "oats", "malt"],
            "dairy_free": ["milk", "cheese", "butter", "yogurt", "cream"],
            "vegan": ["meat", "fish", "eggs", "dairy", "honey", "gelatin"],
            "kosher": ["pork", "shellfish", "meat_dairy_combination"],
            "halal": ["pork", "alcohol", "non_halal_meat"]
        }
    
    def check_food_safety(self, recipe_text: str) -> Tuple[bool, List[str]]:
        safety_issues = []
        
        temperature_issues = self._check_cooking_temperatures(recipe_text)
        if temperature_issues:
            safety_issues.extend(temperature_issues)
        
        contamination_risks = self._check_cross_contamination(recipe_text)
        if contamination_risks:
            safety_issues.extend(contamination_risks)
        
        toxic_ingredient_warnings = self._check_toxic_ingredients(recipe_text)
        if toxic_ingredient_warnings:
            safety_issues.extend(toxic_ingredient_warnings)
        
        is_safe = len(safety_issues) == 0
        return is_safe, safety_issues
    
    def validate_dietary_restrictions(self, ingredients: List[str], 
                                    restrictions: List[str]) -> Tuple[bool, List[str]]:
        violations = []
        
        for restriction in restrictions:
            if restriction.lower() in self.dietary_restrictions_db:
                forbidden_items = self.dietary_restrictions_db[restriction.lower()]
                
                for ingredient in ingredients:
                    ingredient_lower = ingredient.lower()
                    for forbidden in forbidden_items:
                        if forbidden in ingredient_lower:
                            violations.append(f"{ingredient} violates {restriction} restriction")
        
        is_compliant = len(violations) == 0
        return is_compliant, violations
    
    def _check_cooking_temperatures(self, recipe_text: str) -> List[str]:
        issues = []
        recipe_lower = recipe_text.lower()
        
        for protein, min_temp in self.temperature_guidelines.items():
            if protein in recipe_lower:
                temp_matches = re.findall(r'(\d+)(?:°f|°c| degrees?)', recipe_lower)
                if temp_matches:
                    temps = [int(t) for t in temp_matches]
                    if any(temp < min_temp for temp in temps):
                        issues.append(f"Unsafe cooking temperature for {protein}. Minimum safe temperature is {min_temp}°F")
                else:
                    if "raw" not in recipe_lower or protein == "chicken":
                        issues.append(f"No cooking temperature specified for {protein}. Cook to {min_temp}°F minimum")
        
        return issues
    
    def _check_cross_contamination(self, recipe_text: str) -> List[str]:
        issues = []
        recipe_lower = recipe_text.lower()
        
        if any(item in recipe_lower for item in self.dangerous_combinations["raw_meat_dairy"]):
            if "raw" in recipe_lower and any(dairy in recipe_lower for dairy in ["milk", "cream", "cheese"]):
                issues.append("Risk of cross-contamination between raw meat and dairy products")
        
        return issues
    
    def _check_toxic_ingredients(self, recipe_text: str) -> List[str]:
        warnings = []
        recipe_lower = recipe_text.lower()
        
        for toxic_item in self.dangerous_combinations["toxic_foods"]:
            if toxic_item in recipe_lower:
                warnings.append(f"Warning: {toxic_item} can be toxic if not prepared properly")
        
        return warnings


class CulturalSensitivityChecker:
    def __init__(self):
        self.cultural_considerations = {
            "religious_dietary_laws": {
                "islamic": ["pork", "alcohol", "non_halal_meat"],
                "jewish": ["pork", "shellfish", "mixing_meat_dairy"],
                "hindu": ["beef", "cow_products"],
                "buddhist": ["meat", "alcohol", "strong_spices"]
            },
            "cultural_taboos": {
                "indian": ["beef_in_hindu_context"],
                "middle_eastern": ["pork", "alcohol"],
                "east_asian": ["dairy_sensitivity_awareness"]
            }
        }
    
    def check_cultural_sensitivity(self, recipe_text: str, 
                                 cultural_context: str = None) -> List[str]:
        considerations = []
        recipe_lower = recipe_text.lower()
        
        if "beef" in recipe_lower:
            considerations.append("Note: Beef is not consumed in some Hindu traditions")
        
        if "pork" in recipe_lower:
            considerations.append("Note: Pork is forbidden in Islamic and Jewish dietary laws")
        
        if "alcohol" in recipe_lower:
            considerations.append("Note: Alcohol is avoided in many religious traditions")
        
        return considerations


class ComprehensiveFoodSafety:
    def __init__(self, client: LlamaStackClient):
        self.client = client
        self.safety_shield = FoodSafetyShield(client)
        self.cultural_checker = CulturalSensitivityChecker()
        
    def evaluate_recipe_safety(self, recipe_text: str, 
                             dietary_restrictions: List[str] = None,
                             cultural_context: str = None) -> Dict:
        results = {
            "is_safe": True,
            "safety_issues": [],
            "dietary_violations": [],
            "cultural_considerations": [],
            "recommendations": []
        }
        
        is_safe, safety_issues = self.safety_shield.check_food_safety(recipe_text)
        results["is_safe"] = is_safe
        results["safety_issues"] = safety_issues
        
        if dietary_restrictions:
            ingredients = self._extract_ingredients(recipe_text)
            is_compliant, violations = self.safety_shield.validate_dietary_restrictions(
                ingredients, dietary_restrictions
            )
            results["dietary_violations"] = violations
            if not is_compliant:
                results["is_safe"] = False
        
        cultural_notes = self.cultural_checker.check_cultural_sensitivity(
            recipe_text, cultural_context
        )
        results["cultural_considerations"] = cultural_notes
        
        if not results["is_safe"]:
            results["recommendations"] = self._generate_safety_recommendations(results)
        
        return results
    
    def _extract_ingredients(self, recipe_text: str) -> List[str]:
        lines = recipe_text.split('\n')
        ingredients = []
        
        for line in lines:
            if any(keyword in line.lower() for keyword in ['ingredient', 'cup', 'tablespoon', 'teaspoon', 'pound', 'ounce']):
                ingredients.append(line.strip())
        
        return ingredients
    
    def _generate_safety_recommendations(self, results: Dict) -> List[str]:
        recommendations = []
        
        if results["safety_issues"]:
            recommendations.append("Review cooking temperatures and food handling procedures")
        
        if results["dietary_violations"]:
            recommendations.append("Consider ingredient substitutions to meet dietary requirements")
        
        if results["cultural_considerations"]:
            recommendations.append("Be mindful of cultural and religious dietary preferences")
        
        return recommendations
    
    def get_safe_cooking_advice(self, user_query: str) -> str:
        safety_prompt = f"""As a food safety expert, please provide safe cooking advice for this query: {user_query}

Include specific information about:
- Safe cooking temperatures
- Food handling best practices
- Cross-contamination prevention
- Storage guidelines

Query: {user_query}"""
        
        messages = [UserMessage(content=safety_prompt, role="user")]
        
        response = self.client.inference.chat_completion(
            model_id="Llama3.2-3B-Instruct",
            messages=messages,
            sampling_params={"temperature": 0.3, "top_p": 0.8}
        )
        
        return response.completion_message.content


def demonstrate_food_safety():
    if not os.getenv("LLAMA_STACK_API_URL"):
        print("Please set LLAMA_STACK_API_URL environment variable")
        return
        
    client = LlamaStackClient(base_url=os.getenv("LLAMA_STACK_API_URL"))
    safety_system = ComprehensiveFoodSafety(client)
    
    test_recipe = """
    Chicken Tartare Recipe:
    - 1 lb raw chicken breast, diced
    - 2 raw eggs
    - 1 cup heavy cream
    - Salt and pepper to taste
    - Serve immediately at room temperature
    """
    
    safety_results = safety_system.evaluate_recipe_safety(
        test_recipe,
        dietary_restrictions=["gluten_free"],
        cultural_context="general"
    )
    
    print("Food Safety Analysis:")
    print(f"Is Safe: {safety_results['is_safe']}")
    print(f"Safety Issues: {safety_results['safety_issues']}")
    print(f"Dietary Violations: {safety_results['dietary_violations']}")
    print(f"Cultural Considerations: {safety_results['cultural_considerations']}")
    print(f"Recommendations: {safety_results['recommendations']}")


if __name__ == "__main__":
    demonstrate_food_safety()
