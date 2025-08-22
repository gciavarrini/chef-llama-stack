#!/usr/bin/env python3

import os
import json
from datetime import datetime
from typing import Dict, List, Optional
from llama_stack_client import LlamaStackClient


class RegionalCuisineTrainer:
    def __init__(self, client: LlamaStackClient):
        self.client = client
        self.regional_datasets = {
            "italian": {
                "focus_areas": ["pasta techniques", "sauce preparation", "regional variations"],
                "cooking_methods": ["risotto stirring", "pizza dough handling", "fresh pasta making"],
                "key_ingredients": ["san marzano tomatoes", "parmigiano reggiano", "extra virgin olive oil"]
            },
            "korean": {
                "focus_areas": ["fermentation techniques", "kimchi preparation", "banchan variety"],
                "cooking_methods": ["proper kimchi fermentation", "bulgogi marination", "rice cooking"],
                "key_ingredients": ["gochujang", "doenjang", "sesame oil", "napa cabbage"]
            },
            "french": {
                "focus_areas": ["classical techniques", "sauce mastery", "pastry fundamentals"],
                "cooking_methods": ["mother sauce preparation", "knife skills", "pastry lamination"],
                "key_ingredients": ["butter", "shallots", "wine", "herbs de provence"]
            },
            "dominican": {
                "focus_areas": ["plantain preparation", "rice and beans", "tropical flavors"],
                "cooking_methods": ["mangu preparation", "pollo guisado", "tostones technique"],
                "key_ingredients": ["plantains", "yuca", "cilantro", "sofrito"]
            },
            "polish": {
                "focus_areas": ["pierogi making", "soup traditions", "preserved foods"],
                "cooking_methods": ["pierogi dough rolling", "kapusta preparation", "kielbasa smoking"],
                "key_ingredients": ["sauerkraut", "dill", "caraway seeds", "poppy seeds"]
            },
            "czech": {
                "focus_areas": ["dumpling varieties", "beer cooking", "hearty stews"],
                "cooking_methods": ["bread dumpling preparation", "goulash techniques", "beer braising"],
                "key_ingredients": ["bread", "beer", "paprika", "marjoram"]
            }
        }
    
    def create_training_dataset(self, cuisine_type: str, 
                              personal_experiences: List[Dict]) -> List[Dict]:
        if cuisine_type not in self.regional_datasets:
            raise ValueError(f"Cuisine type {cuisine_type} not supported")
        
        cuisine_data = self.regional_datasets[cuisine_type]
        training_examples = []
        
        base_examples = self._generate_base_cuisine_examples(cuisine_type, cuisine_data)
        training_examples.extend(base_examples)
        
        experience_examples = self._incorporate_personal_experiences(
            cuisine_type, personal_experiences
        )
        training_examples.extend(experience_examples)
        
        technique_examples = self._generate_technique_examples(cuisine_type, cuisine_data)
        training_examples.extend(technique_examples)
        
        return training_examples
    
    def _generate_base_cuisine_examples(self, cuisine_type: str, 
                                      cuisine_data: Dict) -> List[Dict]:
        examples = []
        
        for focus_area in cuisine_data["focus_areas"]:
            example = {
                "instruction": f"Explain the traditional {cuisine_type} technique for {focus_area}",
                "input": "",
                "output": f"In authentic {cuisine_type} cooking, {focus_area} requires specific attention to traditional methods passed down through generations. The key is understanding the cultural context and regional variations that make this technique unique to {cuisine_type} cuisine."
            }
            examples.append(example)
        
        for method in cuisine_data["cooking_methods"]:
            example = {
                "instruction": f"How do you properly execute {method} in {cuisine_type} cooking?",
                "input": "",
                "output": f"The traditional {cuisine_type} approach to {method} involves careful attention to timing, temperature, and ingredient quality. This technique reflects the culinary wisdom developed over centuries in {cuisine_type} kitchens."
            }
            examples.append(example)
        
        return examples
    
    def _incorporate_personal_experiences(self, cuisine_type: str, 
                                        experiences: List[Dict]) -> List[Dict]:
        examples = []
        
        for experience in experiences:
            example = {
                "instruction": f"Share insights about {cuisine_type} cooking based on travel experience",
                "input": experience.get("context", ""),
                "output": f"From my travels in {experience.get('location', 'the region')}, I learned that {experience.get('insight', 'authentic techniques vary by region')}. The local approach to {experience.get('technique', 'traditional cooking')} showed me {experience.get('learning', 'the importance of cultural context in cuisine')}."
            }
            examples.append(example)
        
        return examples
    
    def _generate_technique_examples(self, cuisine_type: str, 
                                   cuisine_data: Dict) -> List[Dict]:
        examples = []
        
        technique_questions = [
            "What makes authentic {cuisine} different from fusion versions?",
            "How do you maintain traditional {cuisine} flavors?",
            "What are common mistakes when cooking {cuisine} food?",
            "Which {cuisine} techniques require the most practice?"
        ]
        
        for question_template in technique_questions:
            question = question_template.format(cuisine=cuisine_type)
            example = {
                "instruction": question,
                "input": "",
                "output": f"Authentic {cuisine_type} cuisine maintains its character through adherence to traditional techniques and high-quality ingredients. The cultural context and regional variations are essential to understanding the true essence of {cuisine_type} cooking."
            }
            examples.append(example)
        
        return examples
    
    def prepare_fine_tuning_job(self, cuisine_type: str, 
                              training_data: List[Dict],
                              model_id: str = "Llama3.2-3B-Instruct") -> Dict:
        job_config = {
            "job_uuid": f"cuisine_training_{cuisine_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            "model_id": model_id,
            "training_data": training_data,
            "hyperparameters": {
                "learning_rate": 0.0001,
                "batch_size": 8,
                "num_epochs": 3,
                "warmup_steps": 100
            },
            "algorithm": "lora",
            "algorithm_config": {
                "rank": 16,
                "alpha": 32,
                "dropout": 0.1,
                "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"]
            }
        }
        
        return job_config
    
    def save_training_dataset(self, training_data: List[Dict], 
                            filename: str) -> str:
        filepath = f"training_datasets/{filename}"
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(training_data, f, ensure_ascii=False, indent=2)
        
        return filepath


class CulinaryModelEvaluator:
    def __init__(self, client: LlamaStackClient):
        self.client = client
        
    def evaluate_cuisine_knowledge(self, model_id: str, 
                                 cuisine_type: str) -> Dict:
        test_questions = [
            f"What are the essential techniques for authentic {cuisine_type} cooking?",
            f"Explain the cultural significance of ingredients in {cuisine_type} cuisine",
            f"How do regional variations affect {cuisine_type} cooking methods?",
            f"What common mistakes should be avoided when preparing {cuisine_type} dishes?"
        ]
        
        results = {
            "model_id": model_id,
            "cuisine_type": cuisine_type,
            "test_date": datetime.now().isoformat(),
            "evaluations": []
        }
        
        for question in test_questions:
            response = self._get_model_response(model_id, question)
            evaluation = self._evaluate_response_quality(response, cuisine_type)
            
            results["evaluations"].append({
                "question": question,
                "response": response,
                "quality_score": evaluation["score"],
                "authenticity_score": evaluation["authenticity"],
                "cultural_accuracy": evaluation["cultural_accuracy"]
            })
        
        return results
    
    def _get_model_response(self, model_id: str, question: str) -> str:
        try:
            response = self.client.inference.chat_completion(
                model_id=model_id,
                messages=[{"role": "user", "content": question}],
                sampling_params={"temperature": 0.7, "top_p": 0.9}
            )
            return response.completion_message.content
        except Exception as e:
            return f"Error getting response: {str(e)}"
    
    def _evaluate_response_quality(self, response: str, cuisine_type: str) -> Dict:
        quality_indicators = [
            "traditional", "authentic", "technique", "method", "ingredient",
            "cultural", "regional", "preparation", "cooking", "flavor"
        ]
        
        response_lower = response.lower()
        quality_score = sum(1 for indicator in quality_indicators if indicator in response_lower)
        quality_score = min(quality_score / len(quality_indicators), 1.0)
        
        authenticity_keywords = [cuisine_type.lower(), "traditional", "authentic", "regional"]
        authenticity_score = sum(1 for keyword in authenticity_keywords if keyword in response_lower)
        authenticity_score = min(authenticity_score / len(authenticity_keywords), 1.0)
        
        cultural_keywords = ["culture", "tradition", "heritage", "family", "generation"]
        cultural_accuracy = sum(1 for keyword in cultural_keywords if keyword in response_lower)
        cultural_accuracy = min(cultural_accuracy / len(cultural_keywords), 1.0)
        
        return {
            "score": quality_score,
            "authenticity": authenticity_score,
            "cultural_accuracy": cultural_accuracy
        }


def demonstrate_fine_tuning():
    if not os.getenv("LLAMA_STACK_API_URL"):
        print("Please set LLAMA_STACK_API_URL environment variable")
        return
        
    client = LlamaStackClient(base_url=os.getenv("LLAMA_STACK_API_URL"))
    trainer = RegionalCuisineTrainer(client)
    evaluator = CulinaryModelEvaluator(client)
    
    personal_experiences = [
        {
            "location": "Tuscany, Italy",
            "context": "Learning pasta making from local nonna",
            "technique": "hand-rolled pici pasta",
            "insight": "the importance of flour quality and hand technique",
            "learning": "patience and feel are more important than precise measurements"
        },
        {
            "location": "Seoul, South Korea", 
            "context": "Traditional kimchi making workshop",
            "technique": "proper fermentation timing",
            "insight": "temperature and salt ratios affect fermentation speed",
            "learning": "traditional methods adapt to seasonal changes"
        }
    ]
    
    italian_dataset = trainer.create_training_dataset("italian", personal_experiences)
    print(f"Created Italian cuisine training dataset with {len(italian_dataset)} examples")
    
    job_config = trainer.prepare_fine_tuning_job("italian", italian_dataset)
    print(f"Fine-tuning job configured: {job_config['job_uuid']}")
    
    dataset_path = trainer.save_training_dataset(italian_dataset, "italian_cuisine_training.json")
    print(f"Training dataset saved to: {dataset_path}")
    
    evaluation_results = evaluator.evaluate_cuisine_knowledge("Llama3.2-3B-Instruct", "italian")
    print(f"Model evaluation completed with {len(evaluation_results['evaluations'])} test questions")


if __name__ == "__main__":
    demonstrate_fine_tuning()
