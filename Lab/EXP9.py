import numpy as np
np.random.seed(42)
states = 6
actions = 3
gamma = 0.95
q = np.zeros((states, actions))
returns = [[[] for _ in range(actions)] for _ in range(states)]
for episode in range(3000):
    state = 0
    trajectory = []
    while state < states - 1:
        action = np.random.randint(actions)
        next_state = min(states - 1, state + 1 + (1 if np.random.rand() < 0.3 else 0))
        reward = 5.0 if next_state == states - 1 else -1.0 * action
        trajectory.append((state, action, reward))
        state = next_state
    total = 0.0
    visited = set()
    for state, action, reward in reversed(trajectory):
        total = reward + gamma * total
        pair = (state, action)
        if pair not in visited:
            visited.add(pair)
            returns[state][action].append(total)
            q[state, action] = np.mean(returns[state][action])
print("monte_carlo_action_values=")
print(np.round(q, 3))
