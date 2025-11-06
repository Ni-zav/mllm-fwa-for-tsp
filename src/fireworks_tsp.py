import numpy as np
import random
import matplotlib.pyplot as plt
from typing import List, Tuple

class TSPFireworksAlgorithm:
    def __init__(self, num_cities: int, distance_matrix: np.ndarray, num_fireworks: int = 10, num_sparks: int = 50):
        self.num_cities = num_cities
        self.distance_matrix = distance_matrix
        self.num_fireworks = num_fireworks
        self.num_sparks = num_sparks
        self.fireworks = self.initialize_fireworks()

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
    
    fwa = TSPFireworksAlgorithm(num_cities, distance_matrix)
    best_tour, best_distance = fwa.optimize(max_iterations=50)
    
    print(f"Best tour: {best_tour}")
    print(f"Best distance: {best_distance}")
    
    # Plot the best tour
    plt.figure(figsize=(8, 6))
    tour_coords = cities[best_tour + [best_tour[0]]]
    plt.plot(tour_coords[:, 0], tour_coords[:, 1], 'o-')
    plt.title(f"TSP Solution with Distance {best_distance:.2f}")
    plt.show()