# RL_individial_flappy_bird

# Text Flappy Bird: Monte Carlo vs. Sarsa($\lambda$)

This repository contains an implementation and comparative analysis of two Reinforcement Learning algorithms—**Tabular Monte Carlo** and **Linear Sarsa($\lambda$) with Eligibility Traces**—applied to the `TextFlappyBird-v0` environment.

## 📌 Project Overview
The goal of this project is to navigate a bird through infinite pipe gaps using discrete state observations ($dx$, $dy$). We compare a high-variance, unbiased Tabular MC approach against a bootstrapping, linear function approximation Sarsa($\lambda$) approach.

## 🛠 Features
* **Tabular Monte Carlo Control:** Uses First-Visit updates with a decaying $\epsilon$-greedy policy.
* **Linear Sarsa($\lambda$):** Implements eligibility traces and a one-hot feature map for state-action value estimation.
* **Visualization Suite:** Tools for generating:
    * Learning curves (Total Reward vs. Episodes).
    * Value Function Heatmaps (State "desirability").
    * Policy Maps (Optimal action per coordinate).
* **Generalization Testing:** Scripts to evaluate trained agents on modified environment bounds (different heights/gaps).

## 🚀 Getting Started

### Prerequisites
* Python 3.8+
* `numpy`
* `matplotlib`
* `tqdm`
* `gymnasium` (or `gym`)
* `TextFlappyBird` environment

### Installation
```bash
git clone https://github.com/yourusername/flappy-bird-rl.git
cd flappy-bird-rl
pip install -r requirements.txt
```

## 📁 File Structure
* `mc_agent.py`: Implementation of the Tabular Monte Carlo logic.
* `sarsa_agent.py`: Implementation of Sarsa($\lambda$) with linear function approximation.
* `feature_utils.py`: Contains the `feature_map` logic and coordinate-to-index translation.
* `plot_flappy.py`: Visualization utilities for heatmaps and curves.
* `main.py`: Entry point for training and running parameter sweeps.
