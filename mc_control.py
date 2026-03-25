import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import pickle
from collections import defaultdict
from plot_flappy import plot_values_flappybird, plot_policy_flappybird
import sys


def generate_episode_from_Q(env, Q, epsilon, nA):
    """generates an episode from following the epsilon-greedy policy"""
    episode = []
    state, info = env.reset()
    while True:
        action = (
            np.random.choice(np.arange(nA), p=get_probs(Q[state], epsilon, nA))
            if state in Q
            else env.action_space.sample()
        )
        # take a step in the environement
        step = env.step(action)
        next_state, reward, done, info = step[0], step[1], step[2], step[3]
        episode.append((state, action, reward))
        state = next_state
        if done:
            break
    return episode


def get_probs(Q_s, epsilon, nA):
    """obtains the action probabilities corresponding to epsilon-greedy policy"""
    """ policy is epsilon/m + 1-e is we have the argmax otherwise it's epsilon/m"""
    # Return for each action the psobabilities of being selected
    policy_s = np.ones(nA) * epsilon / nA

    # Best action -- greedy
    best_a = np.argmax(Q_s)
    policy_s[best_a] = 1 - epsilon + (epsilon / nA)
    return policy_s


def update_Q(env, episode, Q, alpha, gamma):
    """updates the action-value function estimate using the most recent episode"""
    states, actions, rewards = zip(*episode)
    # prepare for discounting
    discounts = np.array([gamma**i for i in range(len(rewards) + 1)])
    for i, state in enumerate(states):
        old_Q = Q[state][actions[i]]
        # $$Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha (G_t - Q(S_t, A_t))$$
        G_i = sum(discounts[i + 1 :] * rewards[i:])
        Q[state][actions[i]] = old_Q + alpha * (G_i - old_Q)
    return Q


def mc_control_agent(
    env, num_episodes, alpha, gamma=1.0, eps_start=1.0, eps_decay=0.99999, eps_min=0.05
):
    nA = env.action_space.n
    # initialize empty dictionary of arrays
    Q = defaultdict(lambda: np.zeros(nA))
    epsilon = eps_start
    # loop over episodes
    total_rewards = []
    for i_episode in range(1, num_episodes + 1):
        # monitor progress
        if i_episode % 1000 == 0:
            print("\rEpisode {}/{}.".format(i_episode, num_episodes), end="")
            sys.stdout.flush()
        # set the value of epsilon
        epsilon = max(epsilon * eps_decay, eps_min)
        # generate an episode by following epsilon-greedy policy
        episode = generate_episode_from_Q(
            env, Q, epsilon, nA
        )  ## YOUR CODE HERE -- call the appropriate function
        # update the action-value function estimate using the episode
        Q = update_Q(
            env, episode, Q, alpha, gamma
        )  ## YOUR CODE HERE -- call the appropriate function
        # store the total reward for the episode
        total_rewards.append(sum([step[2] for step in episode]))

    # determine the policy corresponding to the final action-value function estimate

    policy = dict((k, np.argmax(v)) for k, v in Q.items())

    return policy, Q, total_rewards
