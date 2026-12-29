import numpy as np

seed = 6
runs = 20
steps = 500
np.random.seed(seed)
true_values = np.random.normal(0.0, 1.0, 5)

def epsilon_greedy(epsilon):
    counts = np.zeros(5)
    values = np.zeros(5)
    rewards = np.zeros(steps)
    for t in range(steps):
        arm = np.random.randint(5) if np.random.rand() < epsilon else np.argmax(values)
        reward = true_values[arm] + np.random.normal()
        counts[arm] += 1
        values[arm] += (reward - values[arm]) / counts[arm]
        rewards[t] = reward
    return rewards

def ucb():
    counts = np.zeros(5)
    values = np.zeros(5)
    rewards = np.zeros(steps)
    for t in range(steps):
        arm = np.argmax(values + np.sqrt(2 * np.log(t + 1) / (counts + 1e-9)))
        reward = true_values[arm] + np.random.normal()
        counts[arm] += 1
        values[arm] += (reward - values[arm]) / counts[arm]
        rewards[t] = reward
    return rewards

def thompson():
    alpha = np.ones(5)
    beta = np.ones(5)
    rewards = np.zeros(steps)
    for t in range(steps):
        arm = np.argmax(np.random.beta(alpha, beta))
        reward = true_values[arm] + np.random.normal()
        alpha[arm] += max(reward, 0)
        beta[arm] += max(-reward, 0)
        rewards[t] = reward
    return rewards

strategies = {"epsilon-greedy": epsilon_greedy(0.1), "ucb": ucb(), "thompson": thompson()}
for name, rewards in strategies.items():
    print(name, "average_reward=", round(float(rewards.mean()), 4), "total_reward=", round(float(rewards.sum()), 4))
