import numpy as np

n = 5
gamma = 0.95
actions = ((-1, 0), (1, 0), (0, -1), (0, 1))
goal = (n - 1, n - 1)
obstacles = {(2, 1), (3, 1)}
values = np.zeros((n, n))
policy = np.zeros((n, n), dtype=int)

for _ in range(1000):
    new_values = np.zeros((n, n))
    for r in range(n):
        for c in range(n):
            state = (r, c)
            if state == goal:
                continue
            dr, dc = actions[int(policy[r, c])]
            nxt = (max(0, min(n - 1, r + dr)), max(0, min(n - 1, c + dc)))
            reward = 5.0 if nxt == goal else (-2.0 if nxt in obstacles else -0.1)
            if nxt in obstacles:
                nxt = state
            new_values[r, c] = reward + gamma * values[nxt]
    if np.max(np.abs(new_values - values)) < 1e-7:
        break
    values = new_values

print("policy_value_function=")
print(np.round(values, 3))
