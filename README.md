# MLLM-Boosted Fireworks Algorithm for TSP

This repository contains an implementation of the Fireworks Algorithm (FWA) enhanced with Multi-modal Large Language Models (MLLM) for solving the Traveling Salesman Problem (TSP), based on the paper ["Using Multi-modal Large Language Model to Boost Fireworks Algorithm's Ability in Settling Challenging Optimization Tasks"](https://arxiv.org/abs/2511.03137) (arXiv:2511.03137v1).

**Paper Links:**
- [Abstract](https://arxiv.org/abs/2511.03137)
- [PDF](https://arxiv.org/pdf/2511.03137v1.pdf)

## Overview

The implementation includes:

1. **Basic Fireworks Algorithm** (`fireworks_tsp.py`): A standard FWA implementation for TSP.
2. **MLLM-Enhanced Fireworks Algorithm** (`mllm_fireworks_tsp.py`): An extension that incorporates MLLM (specifically GPT-4 Vision) to analyze and suggest improvements to TSP tours using visual representations.

## Key Features

- **Critical Part (CP) Concept**: The MLLM analyzes visual representations of TSP tours to identify critical segments that can be optimized.
- **Multi-modal Integration**: Uses GPT-4 Vision to process both textual descriptions and visual plots of TSP solutions.
- **Adaptive Optimization**: Periodically consults the MLLM for suggestions to guide the search process.

## Installation

1. Clone or download this repository.
2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
3. Copy `.env.example` to `.env` and set your OpenAI API key:
   ```
   cp .env.example .env
   # Edit .env and add your OPENAI_API_KEY
   ```

## Environment Configuration

The MLLM-enhanced algorithm requires an OpenAI API key for GPT-4 Vision access. 

- Copy `.env.example` to `.env`
- Add your OpenAI API key: `OPENAI_API_KEY=sk-your-key-here`
- If no API key is provided, the system will use mock responses for demonstration

## Usage

### Basic FWA
```python
from src.fireworks_tsp import TSPFireworksAlgorithm

# Generate TSP instance
num_cities = 20
cities = np.random.rand(num_cities, 2) * 100
distance_matrix = # compute distance matrix

fwa = TSPFireworksAlgorithm(num_cities, distance_matrix)
best_tour, best_distance = fwa.optimize(max_iterations=100)
```

### MLLM-Enhanced FWA
```python
from src.mllm_fireworks_tsp import MLLMEnhancedTSPFireworksAlgorithm

# Same setup as above
fwa = MLLMEnhancedTSPFireworksAlgorithm(num_cities, distance_matrix, cities)
best_tour, best_distance = fwa.optimize(max_iterations=100)
```

## Algorithm Details

### Fireworks Algorithm Basics
- Initialize a population of "fireworks" (TSP tours)
- Each firework "explodes" to generate sparks (neighboring solutions)
- Select the best solutions for the next generation

### MLLM Enhancement
- Generate visual plots of current best tours
- Send images to GPT-4 Vision with prompts to identify optimization opportunities
- Parse suggestions and apply them as additional mutation operators
- Use the "Critical Part" concept to focus on promising regions of the solution space

## Results

The MLLM-enhanced version can potentially achieve better results by leveraging the model's understanding of spatial relationships and optimization heuristics that are difficult to encode algorithmically.

## Note

This is a representative implementation demonstrating the concepts from the paper. For production use, consider:
- More sophisticated prompt engineering
- Better parsing of MLLM responses
- Integration with other optimization techniques
- Handling of API rate limits and costs

## Citation

If you use this code, please cite the original paper:

```
@misc{cen2025multimodallargelanguagemodel,
      title={Using Multi-modal Large Language Model to Boost Fireworks Algorithm's Ability in Settling Challenging Optimization Tasks}, 
      author={Shipeng Cen and Ying Tan},
      year={2025},
      eprint={2511.03137},
      archivePrefix={arXiv},
      primaryClass={cs.AI}
}
```