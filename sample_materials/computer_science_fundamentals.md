# Computer Science & Data Structures Study Guide

## 1. Asymptotic Analysis & Big-O Notation
Big-O notation describes the upper bound of an algorithm's execution time or space requirements as the input size $N$ grows toward infinity.

### Common Complexity Classes:
1. **$O(1)$ - Constant Time**: Execution time remains unchanged regardless of input size.
   - Examples: Accessing an array element by index, push/pop on a stack, inserting into a hash table with no collisions.
2. **$O(\log N)$ - Logarithmic Time**: The problem space is halved at each step.
   - Examples: Binary search on a sorted array, searching in a balanced Binary Search Tree (AVL, Red-Black).
3. **$O(N)$ - Linear Time**: Time scales proportionally with the number of inputs.
   - Examples: Linear search, traversing an unsorted linked list, finding the maximum element in an array.
4. **$O(N \log N)$ - Linearithmic Time**: Typically occurs when dividing a problem recursively and merging linear subproblems.
   - Examples: Merge Sort, QuickSort (average case), HeapSort.
5. **$O(N^2)$ - Quadratic Time**: Nested iterations over the dataset.
   - Examples: Bubble Sort, Selection Sort, Insertion Sort (worst case).
6. **$O(2^N)$ - Exponential Time**: The computation doubles with each addition to the input dataset.
   - Examples: Naive recursive calculation of Fibonacci numbers, power set generation.

---

## 2. Hash Tables & Collision Resolution
A Hash Table is an associative data structure that maps keys to values using a mathematical hash function.
The hash function computes an integer hash code, which is mapped via modulo arithmetic to an array index:
$$\text{index} = \text{hash}(\text{key}) \pmod{\text{capacity}}$$

### Collision Resolution Strategies:
1. **Separate Chaining**:
   - Each array slot points to a linked list (or balanced binary tree in modern implementations like Java 8 HashMap).
   - When two keys hash to the same bucket index, the new element is appended to that bucket's list.
   - **Worst-case**: If all $N$ elements hash to the same bucket, lookup degrades to $O(N)$.
   - **Average-case**: Lookup, insertion, and deletion are $O(1)$.
2. **Open Addressing (Linear Probing / Quadratic Probing / Double Hashing)**:
   - All entries are stored directly in the array table itself.
   - In **Linear Probing**, if slot $k$ is occupied, the algorithm checks $k+1, k+2, \dots$ until an empty slot is discovered.
   - **Drawback**: Suffers from primary clustering, where contiguous blocks of occupied slots build up, slowing down operations.
3. **Load Factor $\alpha$**:
   - Ratio of items to capacity: $\alpha = \frac{N}{M}$.
   - When $\alpha$ exceeds a threshold (typically $0.75$), the hash table automatically resizes (usually doubling capacity) and rehashes all elements.

---

## 3. Trees: Binary Search Trees (BST) & Self-Balancing Trees
A Binary Search Tree satisfies the **BST Invariant**:
For any given node $X$:
- All keys in the left subtree of $X$ are strictly less than $X.\text{key}$.
- All keys in the right subtree of $X$ are strictly greater than $X.\text{key}$.

### Operations and Degeneration:
- **Average-case**: Search, Insert, and Delete take $O(\log N)$ time when the tree is reasonably balanced.
- **Worst-case**: If elements are inserted in monotonically increasing order (e.g., $1, 2, 3, 4, 5$), the tree degenerates into a singly linked list of height $N$, causing operations to degrade to $O(N)$.

### Balanced Trees (AVL & Red-Black Trees):
- **AVL Trees**: Strictly balanced. For every node, the height difference between left and right subtrees (the balance factor) is at most $1$. Rebalancing is achieved through single and double tree rotations.
- **Red-Black Trees**: Loosely balanced using color properties (nodes colored Red or Black). Guarantees that no path from the root to a leaf is more than twice as long as any other path. Used in C++ `std::map` and Java `TreeMap`.

---

## 4. Dynamic Programming (DP) & Memoization
Dynamic Programming is an optimization technique used to solve complex problems by breaking them down into overlapping subproblems and optimal substructures.

### Two Key Ingredients for DP:
1. **Optimal Substructure**: The optimal solution to the problem can be constructed from the optimal solutions to its subproblems.
2. **Overlapping Subproblems**: The same smaller subproblems are computed repeatedly rather than generating new subproblems at each step.

### Approaches:
- **Top-Down (Memoization)**:
  - Preserves the intuitive recursive formulation of the problem.
  - An auxiliary data structure (cache/hash map/array) stores the returned value of each recursive call before returning it.
  - Subproblems are computed on-demand.
- **Bottom-Up (Tabulation)**:
  - Eliminates recursion entirely to avoid call-stack overhead and stack overflows.
  - Iteratively fills an $N$-dimensional array starting from base cases up to the target value.

### Classic Problem: 0/1 Knapsack:
Given $N$ items with weights $w_i$ and values $v_i$, and a knapsack of capacity $W$, determine the maximum value achievable without exceeding weight $W$.
State definition: $DP[i][w]$ represents the maximum value using a subset of the first $i$ items with total weight at most $w$:
$$DP[i][w] = \max(DP[i-1][w], DP[i-1][w - w_i] + v_i)$$

---

## 5. Graph Algorithms: Traversals & Shortest Paths
A Graph $G = (V, E)$ consists of vertices $V$ and edges $E$.

### Breadth-First Search (BFS):
- Explores vertices level-by-level in concentric rings starting from the source node.
- Uses a **FIFO Queue**.
- Time complexity: $O(V + E)$ using an adjacency list.
- **Application**: Finds the shortest path in an unweighted graph.

### Depth-First Search (DFS):
- Explores as deeply as possible along each branch before backtracking.
- Uses a **LIFO Stack** (or recursion call stack).
- Time complexity: $O(V + E)$.
- **Applications**: Topological sorting in Directed Acyclic Graphs (DAG), cycle detection, finding connected components.

### Dijkstra's Shortest Path Algorithm:
- Finds the shortest path from a single source node to all other vertices in a weighted graph with **non-negative edge weights**.
- Uses a **Min-Priority Queue** (Min-Heap).
- Greedily selects the unvisited node with the smallest tentative distance, updates distances to its neighbors (relaxation step: $\text{dist}[v] = \min(\text{dist}[v], \text{dist}[u] + \text{weight}(u, v))$), and marks $u$ as visited.
- Time complexity: $O((V + E) \log V)$ with a binary heap.
