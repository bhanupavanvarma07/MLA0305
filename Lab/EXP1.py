import numpy as np

np.random.seed(1)
rows = 5
cols = 5
start = (0, 0)
goal = (4, 4)
dirt = {(2, 2), (1, 3)}
obstacles = {(2, 1), (3, 1)}
actions = ((-1, 0), (1, 0), (0, -1), (0, 1))
gamma = 0.95

def transition(state, action):
    if state == goal:
        return goal, 0.0
    dr, dc = actions[action]
    nxt = (max(0, min(rows - 1, state[0] + dr)), max(0, min(cols - 1, state[1] + dc)))
    if nxt in obstacles:
        return state, -1.0
    if nxt in dirt:
        return nxt, 1.0
    if nxt == goal:
        return nxt, 5.0
    return nxt, -0.05

values = np.zeros((rows, cols))
policy = np.zeros((rows, cols), dtype=int)
for _ in range(500):
    new_values = np.zeros_like(values)
    for r in range(rows):
        for c in range(cols):
            state = (r, c)
            if state == goal:
                continue
            candidate = []
            for action in range(4):
                nxt, reward = transition(state, action)
                candidate.append(reward + gamma * values[nxt])
            new_values[r, c] = max(candidate)
            policy[r, c] = int(np.argmax(candidate))
    if np.max(np.abs(new_values - values)) < 1e-6:
        break
    values = new_values

state = start
path = [state]
for _ in range(100):
    if state == goal:
        break
    state, _ = transition(state, int(policy[state]))
    path.append(state)

print("title=Autonomous cleaning robot MDP on a 5x5 grid")
print("optimal_state_values=")
print(np.round(values, 3))
print("path=", path)
