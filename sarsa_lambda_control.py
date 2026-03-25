import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import pickle
from collections import defaultdict
from plot_flappy import plot_values_flappybird, plot_policy_flappybird


def feature_map(state, action, x_range=14, y_range=24, y_offset=11):
    """
    Translates discrete (x, y) coordinates into a unique index in the weight vector.
    """
    x, y = state

    # Apply the user-defined offset to handle negative vertical distances
    y_adj = int(y + y_offset)

    # Clip values to ensure they stay within the array bounds [0, range-1]
    x_idx = int(np.clip(x, 0, x_range - 1))
    y_idx = int(np.clip(y_adj, 0, y_range - 1))

    # Flatten 2D state + 1D action into a 1D index
    # Formula: (x * total_y_range * num_actions) + (y * num_actions) + action
    index = (x_idx * y_range * 2) + (y_idx * 2) + action

    return [int(index)]


def get_q_value(state, action, w, feature_map):
    """Calculate q values as an linear combination of w and the feature_map"""
    active_features = feature_map(state, action)
    return np.sum(w[active_features])


def epsilon_greedy_policy(state, w, feature_map, nA, epsilon):
    """Get epsilon-greedy policy based on the current information"""
    if np.random.rand() < epsilon:
        return np.random.randint(nA)
    else:
        q_values = [get_q_value(state, a, w, feature_map) for a in range(nA)]
        return np.argmax(q_values)


def get_q_dict_sarsa(w, feature_map_func, env_info, nA):
    """
    Automatically generates a Q-dictionary based on env_info ranges.
    """
    Q = {}
    x_range = env_info["x_range"]
    y_range = env_info["y_range"]
    y_offset = env_info["y_offset"]

    # Iterate through all possible X and Y relative to the offset
    for x in range(x_range):
        # Y goes from -offset to (y_range - offset)
        for y_raw in range(-y_offset, y_range - y_offset):
            state = (x, y_raw)
            Q[state] = np.zeros(nA)
            for action in range(nA):
                idx = feature_map_func(state, action)
                Q[state][action] = np.sum(w[idx])
    return Q


def get_policy_dict_sarsa(w, feature_map_func, env_info, nA):
    """
    Automatically generates a Policy dictionary based on env_info ranges.
    """
    policy = {}
    x_range = env_info["x_range"]
    y_range = env_info["y_range"]
    y_offset = env_info["y_offset"]

    for x in range(x_range):
        for y_raw in range(-y_offset, y_range - y_offset):
            state = (x, y_raw)
            q_values = [np.sum(w[feature_map_func(state, a)]) for a in range(nA)]
            policy[state] = np.argmax(q_values)
    return policy


def sarsa_lambda_control_agent(
    env, env_info, num_episodes, alpha, gamma, lambd, epsilon
):
    nA = env.action_space.n

    updated_feature_map = lambda state, action: feature_map(
        state,
        action,
        x_range=env_info["x_range"],
        y_range=env_info["y_range"],
        y_offset=env_info["y_offset"],
    )
    n_features = env_info["x_range"] * env_info["y_range"] * 2

    # INITIALIZE w (Weights) and z (Traces) as ARRAYS, not dictionaries
    w = np.zeros(n_features)

    rewards_history = []
    for i_episode in range(1, num_episodes + 1):
        # Reset z for each episode
        # START NEW EPISODE

        z = np.zeros(n_features)

        state, info = env.reset()

        # Choose A using epsilon-greedy (which uses get_q_value internally)
        action = epsilon_greedy_policy(state, w, updated_feature_map, nA, epsilon)

        total_reward = 0
        # Loop for the episode
        while True:
            # Take a new step and get an observation and reward
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            active_features = updated_feature_map(state, action)

            # Calculating the TD error (difference between the expectation and what actually happened)
            # $\delta = R + \gamma \hat{q}(S', A', \mathbf{w}) - \hat{q}(S, A, \mathbf{w})$
            delta = reward
            total_reward += reward

            # Update Delta and Traces for current active features
            for i in active_features:
                delta -= w[i]  # delta = reward - sum of weights
                z[i] += 1  # accumulating traces

            # if S' is terminal, then I update the weights and go to next episode
            if done:
                w += alpha * delta * z
                break

            # if S' is not terminal, go to next actino (from my policy)
            next_action = epsilon_greedy_policy(
                next_state, w, updated_feature_map, nA, epsilon
            )

            # Now, for the next feature map, I update my delta with the discounted next state value
            next_active_features = updated_feature_map(next_state, next_action)
            for i in next_active_features:
                delta += gamma * w[i]

            # Final weight update and trace decay
            w += alpha * delta * z
            z *= gamma * lambd

            state, action = next_state, next_action

        rewards_history.append(total_reward)

    q_sarsa = get_q_dict_sarsa(w, updated_feature_map, env_info, nA=2)

    policy_sarsa = get_policy_dict_sarsa(w, updated_feature_map, env_info, nA=2)

    return w, rewards_history, q_sarsa, policy_sarsa
