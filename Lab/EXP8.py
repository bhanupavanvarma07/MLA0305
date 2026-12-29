import numpy as np
np.random.seed(8)
nodes = ["warehouse", "A", "B", "C", "destination"]
edges = {(0,1):1,(1,2):2,(1,3):3,(2,4):2,(3,4):1,(0,2):4}
arr = np.full((5,5), np.inf)
for (u,v), w in edges.items():
    arr[u,v]=w
    arr[v,u]=w
start, goal = 0, 4
cost = np.full(5, np.inf)
cost[start]=0
previous=[-1]*5
unvisited=set(range(5))
while unvisited:
    u=min(unvisited,key=lambda x:cost[x])
    unvisited.remove(u)
    for v in unvisited:
        if arr[u,v] < np.inf:
            candidate=cost[u]+arr[u,v]
            if candidate<cost[v]:
                cost[v]=candidate
                previous[v]=u
path=[]
node=goal
while node!=-1:
    path.append(nodes[node])
    node=previous[node]
print("safest_shortest_route=", list(reversed(path)), "cost=", round(cost[goal],2))
