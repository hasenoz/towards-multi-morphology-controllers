# Towards Multi-Morphology Controllers (Controller Architecture Experiments)

**Author of this fork & experiments:** Hasen Özaytürk  
**Original work date:** April 2025 (cleaned up for GitHub later)  
**Upstream repository:** [mertan-a/towards-multi-morphology-controllers](https://github.com/mertan-a/towards-multi-morphology-controllers) (Mertan & Cheney, GECCO '24)

This fork contains controller architecture experiments and stability fixes built on top of the upstream codebase. The goal was to test whether changing the neural network controller architecture (residual blocks, LayerNorm/BatchNorm, LeakyReLU, Dropout, and `tanh` outputs) improves locomotion fitness and archive coverage in MAP-Elites co-optimization on EvoGym (`Walker-v0`).

---

## Changes from Upstream

1. **Controller architectures ([`src/networks.py`](src/networks.py))**
   - `NeuralNetwork` (centralized): changed to `input -> 128 -> 64 -> output` with `BatchNorm1d`, `LeakyReLU`, `Dropout(0.2)`, and `torch.tanh` instead of `sigmoid(x) - 0.4`.
   - `NeuralNetworkModular` (decentralized): replaced the small MLP with `Linear(input, 128) -> LayerNorm -> LeakyReLU(0.1) -> Dropout(0.2) -> 2x ResidualBlock(128) -> Dropout(0.2) -> Linear(128, output) -> tanh`, using `LayerNorm` for small batches and Kaiming uniform initialization.
2. **Memory and crash fixes ([`src/algorithms.py`](src/algorithms.py))**
   - Disabled per-generation full archive pickling (`pickle_map()` and `map.pkl`) to stop OOM/segfault crashes after ~40-50 generations. `best.pkl` and `fitness_over_time.txt` are still saved.
3. **File descriptor leak fix ([`src/simulator.py`](src/simulator.py))**
   - Added `env.close()` in `simulate_ind()` to prevent `Too many open files (EMFILE)` errors on longer runs.
4. **CLI defaults ([`src/main.py`](src/main.py))**
   - Added default values for `-ea`, `-nrp`, `-nrg`, `-nri`, and `-jt`.
5. **Runtime notes**
   - On Linux, raising the open file limit (`ulimit -n 4096`) and keeping `--gif_every` high (e.g. `50`) helped avoid crashes past 50 generations.

---

## Experimental Results (`Walker-v0`, April 2025)

All runs below used MAP-Elites (`-ea qd -jt cooptimize`) on `Walker-v0`:

| Exp. ID | Generations | Parents | Controller | Notes | Best Fitness | Map Occupancy |
| :---: | :---: | :---: | :--- | :--- | :---: | :---: |
| 18 | 50 | 50 | `CENTRALIZED` | Upstream baseline MLP | -3.0997 | 183 / 625 |
| 21 | 50 | 50 | `CENTRALIZED` | BatchNorm1d, LeakyReLU, Dropout, tanh | -2.3377 | 193 / 625 |
| 4 | 100 | 16 | `DECENTRALIZED` | Upstream modular baseline | -3.0341 | 172 / 625 |
| 23 | 50 | 50 | `DECENTRALIZED` | Modular baseline (50 parents) | -1.8588 | 193 / 625 |
| 10 | 50 | 100 | `DECENTRALIZED` | ResidualBlock, LayerNorm, Dropout, LeakyReLU | -0.7508 | 224 / 625 |
| 25 | 150 | 100 | `DECENTRALIZED` | Final architecture (150 generations) | **+0.1612** | 275 / 625 |
| **26** | **249** | **100** | `DECENTRALIZED` | **Final architecture (passed 0.6 at gen 77, peak at gen 233)** | **+4.3184** | **287 / 625** |

### Evolution Progression (GIFs)

<table>
  <tr>
    <td align="center"><b>Early Generation (Fitness: -4.46)</b><br><img src="assets/exp_early_fitness_-4.46.gif" width="280"/></td>
    <td align="center"><b>Exp. 23: Modular Baseline (Fitness: -1.85)</b><br><img src="assets/exp23_baseline_fitness_-1.85.gif" width="280"/></td>
  </tr>
  <tr>
    <td align="center"><b>Exp. 25: Final Architecture, 150 gen (Fitness: +0.16)</b><br><img src="assets/exp25_positive_fitness_0.16.gif" width="280"/></td>
    <td align="center"><b>Exp. 26: Best Run, Gen 233 (Fitness: +4.31)</b><br><img src="assets/exp26_best_fitness_4.31.gif" width="280"/></td>
  </tr>
</table>

---

## Upstream Project Overview

This codebase is based on the paper [Towards Multi-Morphology Controllers with Diversity and Knowledge Distillation](https://dl.acm.org/doi/abs/10.1145/3638529.3654013) ([arXiv](https://arxiv.org/abs/2404.14625)).

### A *really* short summary

We use QD to build an archive of robot-controller pairs with distinct morphologies, optimized for the locomotion task. This archive can be distilled into a single controller that can also generalize well to unseen morphologies.

<div align='center'>
<img src="assets/teaser.png"></img>
</div>

### Main components of the code

There are three main components:

1) [QD for domain exploration](src/main.py) -- runs MAP-Elites algorithm to build an archive of solutions.
2) [Dataset creation](src/create_dataset.py) -- takes an archive and creates a dataset by simulating individuals.
3) [Distillation](src/distill.py) -- takes a dataset and trains a network with it in a supervised fashion.

### Watch the behaviors of the robots

With a little bit of explanation as well:

https://github.com/mertan-a/towards-multi-morphology-controllers/assets/34231008/e4cf08af-ed28-47c1-a89a-6736ef25e236

## Original Paper Citation

If you use the original framework or upstream codebase, please cite:

```
@inproceedings{10.1145/3638529.3654013,
author = {Mertan, Alican and Cheney, Nick},
title = {Towards Multi-Morphology Controllers with Diversity and Knowledge Distillation},
year = {2024},
isbn = {9798400704949},
publisher = {Association for Computing Machinery},
address = {New York, NY, USA},
url = {https://doi.org/10.1145/3638529.3654013},
doi = {10.1145/3638529.3654013},
abstract = {Finding controllers that perform well across multiple morphologies is an important milestone for large-scale robotics, in line with recent advances via foundation models in other areas of machine learning. However, the challenges of learning a single controller to control multiple morphologies make the 'one robot one task' paradigm dominant in the field. To alleviate these challenges, we present a pipeline that: (1) leverages Quality Diversity algorithms like MAP-Elites to create a dataset of many single-task/single-morphology teacher controllers, then (2) distills those diverse controllers into a single multi-morphology controller that performs well across many different body plans by mimicking the sensory-action patterns of the teacher controllers via supervised learning. The distilled controller scales well with the number of teachers/morphologies and shows emergent properties. It generalizes to unseen morphologies in a zero-shot manner, providing robustness to morphological perturbations and instant damage recovery. Lastly, the distilled controller is also independent of the teacher controllers - we can distill the teacher's knowledge into any controller model, making our approach synergistic with architectural improvements and existing training algorithms for teacher controllers.},
booktitle = {Proceedings of the Genetic and Evolutionary Computation Conference},
pages = {367–376},
numpages = {10},
keywords = {evolutionary robotics, soft robotics, brain-body co-optimization},
location = {Melbourne, VIC, Australia},
series = {GECCO '24}
}
```
