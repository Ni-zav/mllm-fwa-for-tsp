import numpy as np
import random
import matplotlib.pyplot as plt
from typing import List, Tuple
import openai
import io
import base64
import os
from dotenv import load_dotenv

class MLLMEnhancedTSPFireworksAlgorithm:
    def __init__(self, num_cities: int, distance_matrix: np.ndarray, cities: np.ndarray, 
                 num_fireworks: int = 10, num_sparks: int = 50):
        self.num_cities = num_cities
        self.distance_matrix = distance_matrix
        self.cities = cities
        self.num_fireworks = num_fireworks
        self.num_sparks = num_sparks
        self.fireworks = self.initialize_fireworks()
        
        # Load environment variables
        load_dotenv()
        api_key = os.getenv('OPENAI_API_KEY')
        if api_key:
            openai.api_key = api_key
        else:
            print("Warning: OPENAI_API_KEY not found in .env file. MLLM features will be mocked.")

    def initialize_fireworks(self) -> List[List[int]]:
        fireworks = []
        for _ in range(self.num_fireworks):
            tour = list(range(self.num_cities))
            random.shuffle(tour)
            fireworks.append(tour)
        return fireworks

    def calculate_fitness(self, tour: List[int]) -> float:
        total_distance = 0
        for i in range(len(tour)):
            total_distance += self.distance_matrix[tour[i]][tour[(i+1) % len(tour)]]
        return total_distance

    def plot_tour(self, tour: List[int]) -> str:
        """Generate base64 encoded image of the tour"""
        plt.figure(figsize=(8, 6))
        tour_coords = self.cities[tour + [tour[0]]]
        plt.plot(tour_coords[:, 0], tour_coords[:, 1], 'o-')
        plt.title("Current TSP Tour")
        plt.axis('off')
        
        buf = io.BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight')
        plt.close()
        buf.seek(0)
        image_base64 = base64.b64encode(buf.read()).decode('utf-8')
        return f"data:image/png;base64,{image_base64}"

    def get_mllm_suggestion(self, tour: List[int]) -> str:
        """Use MLLM to get suggestion for improving the tour"""
        if not openai.api_key:
            # Mock response
            return "Mock MLLM suggestion: Try swapping cities 5 and 10 to reduce crossings."
        
        image_data = self.plot_tour(tour)
        
        response = openai.ChatCompletion.create(
            model="gpt-4-vision-preview",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "This is a Traveling Salesman Problem tour. Suggest a specific improvement by identifying a critical part (segment of the path) that could be optimized and how to change it. Be concise."},
                        {"type": "image_url", "image_url": {"url": image_data}}
                    ]
                }
            ],
            max_tokens=150
        )
        return response.choices[0].message.content

    def apply_critical_part_optimization(self, tour: List[int], suggestion: str) -> List[int]:
        """Parse MLLM suggestion and apply to tour"""
        # Simple parsing - in practice, this would need better NLP
        new_tour = tour.copy()
        if "swap" in suggestion.lower():
            # Extract city indices from suggestion
            words = suggestion.split()
            indices = [int(word) for word in words if word.isdigit() and 0 <= int(word) < self.num_cities]
            if len(indices) >= 2:
                i, j = indices[:2]
                new_tour[i], new_tour[j] = new_tour[j], new_tour[i]
        elif "reverse" in suggestion.lower():
            # Reverse a segment
            start = random.randint(0, self.num_cities // 2)
            end = random.randint(start + 2, self.num_cities)
            new_tour[start:end] = reversed(new_tour[start:end])
        return new_tour

    def explode_firework(self, firework: List[int]) -> List[List[int]]:
        sparks = []
        fitness = self.calculate_fitness(firework)
        
        # Explosion sparks
        for _ in range(self.num_sparks // 2):
            spark = firework.copy()
            # Swap two random cities
            i, j = random.sample(range(self.num_cities), 2)
            spark[i], spark[j] = spark[j], spark[i]
            sparks.append(spark)
        
        # Gaussian sparks
        for _ in range(self.num_sparks // 2):
            spark = firework.copy()
            # Apply Gaussian mutation
            for i in range(self.num_cities):
                if random.random() < 0.1:  # mutation rate
                    j = int(np.random.normal(i, self.num_cities / 10)) % self.num_cities
                    spark[i], spark[j] = spark[j], spark[i]
            sparks.append(spark)
        
        # MLLM-enhanced spark
        suggestion = self.get_mllm_suggestion(firework)
        mllm_spark = self.apply_critical_part_optimization(firework, suggestion)
        sparks.append(mllm_spark)
        
        return sparks

    def select_best(self, population: List[List[int]], num_best: int) -> List[List[int]]:
        population_with_fitness = [(tour, self.calculate_fitness(tour)) for tour in population]
        population_with_fitness.sort(key=lambda x: x[1])
        return [tour for tour, _ in population_with_fitness[:num_best]]

    def optimize(self, max_iterations: int = 100) -> Tuple[List[int], float]:
        population = self.fireworks.copy()
        
        for iteration in range(max_iterations):
            all_candidates = population.copy()
            
            for firework in population:
                sparks = self.explode_firework(firework)
                all_candidates.extend(sparks)
            
            population = self.select_best(all_candidates, self.num_fireworks)
            
            best_fitness = self.calculate_fitness(population[0])
            print(f"Iteration {iteration + 1}: Best fitness = {best_fitness}")
            
            # Periodically use MLLM for critical part analysis
            if iteration % 10 == 0:
                suggestion = self.get_mllm_suggestion(population[0])
                print(f"MLLM Suggestion: {suggestion}")
        
        best_tour = population[0]
        best_fitness = self.calculate_fitness(best_tour)
        return best_tour, best_fitness

# Example usage
if __name__ == "__main__":
    # Generate random TSP instance
    num_cities = 20
    cities = np.random.rand(num_cities, 2) * 100
    distance_matrix = np.zeros((num_cities, num_cities))
    for i in range(num_cities):
        for j in range(num_cities):
            distance_matrix[i][j] = np.linalg.norm(cities[i] - cities[j])
    
    # The API key will be loaded from .env file
    fwa = MLLMEnhancedTSPFireworksAlgorithm(num_cities, distance_matrix, cities)
    best_tour, best_distance = fwa.optimize(max_iterations=50)
    
    print(f"Best tour: {best_tour}")
    print(f"Best distance: {best_distance}")
    
    # Plot the best tour
    plt.figure(figsize=(8, 6))
    tour_coords = cities[best_tour + [best_tour[0]]]
    plt.plot(tour_coords[:, 0], tour_coords[:, 1], 'o-')
    plt.title(f"MLLM-Enhanced TSP Solution with Distance {best_distance:.2f}")
    plt.show()