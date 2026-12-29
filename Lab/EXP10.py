import numpy as np

np.random.seed(10)
length = 10
values = np.zeros(length)
weights = np.zeros(length)
alpha = 0.03
gamma = 0.95

for episode in range(1800):
    position = 0
    states = []
    rewards = []
    for _ in range(length):
        probability = 1.0 / (1.0 + np.exp(-weights[position]))
        action = 0 if np.random.rand() < probability else 1
        states.append(position)
        position = max(0, min(length - 1, position + (1 if action == 0 else -1)))
        reward = 1.0 if position == length - 1 else -0.01
        rewards.append(reward)
        if position == length - 1:
            break
    returns = np.zeros(len(rewards))
    total = 0.0
    for i in range(len(rewards) - 1, -1, -1):
        total = rewards[i] + gamma * total
        returns[i] = total
    for i, state in enumerate(states):
        probability = 1.0 / (1.0 + np.exp(-weights[state]))
        weights[state] += alpha * returns[i] * (1.0 - probability)

print("policy_gradient_weights=", np.round(weights, 4))
print("learned_policy=", ["right" if w >= 0 else "left" for w in weights])
