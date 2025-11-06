import sys
sys.path.insert(0, 's:\\_nigel\\svein-obsidian\\research\\ArXiv\\2511.03137v1\\src')
import numpy as np
from fireworks_tsp import TSPFireworksAlgorithm
from mllm_fireworks_tsp import MLLMEnhancedTSPFireworksAlgorithm

def compare_algorithms(num_cities=20, max_iterations=50, num_runs=3):
    results = {"basic": [], "mllm": []}
    
    for run in range(num_runs):
        print(f"Run {run + 1}/{num_runs}")
        
        # Generate TSP instance
        cities = np.random.rand(num_cities, 2) * 100
        distance_matrix = np.zeros((num_cities, num_cities))
        for i in range(num_cities):
            for j in range(num_cities):
                distance_matrix[i][j] = np.linalg.norm(cities[i] - cities[j])
        
        # Basic FWA
        fwa_basic = TSPFireworksAlgorithm(num_cities, distance_matrix)
        _, best_distance_basic = fwa_basic.optimize(max_iterations)
        results["basic"].append(best_distance_basic)
        
        # MLLM-enhanced FWA
        fwa_mllm = MLLMEnhancedTSPFireworksAlgorithm(num_cities, distance_matrix, cities)
        _, best_distance_mllm = fwa_mllm.optimize(max_iterations)
        results["mllm"].append(best_distance_mllm)
        
        print(f"  Basic FWA: {best_distance_basic:.2f}")
        print(f"  MLLM FWA:  {best_distance_mllm:.2f}")
    
    print("\nAverage Results:")
    print(f"Basic FWA: {np.mean(results['basic']):.2f} ± {np.std(results['basic']):.2f}")
    print(f"MLLM FWA:  {np.mean(results['mllm']):.2f} ± {np.std(results['mllm']):.2f}")
    
    improvement = (np.mean(results['basic']) - np.mean(results['mllm'])) / np.mean(results['basic']) * 100
    print(f"Improvement: {improvement:.2f}%")

if __name__ == "__main__":
    compare_algorithms()