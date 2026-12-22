# PSO — Particle Movement Pseudocode

Particle Swarm Optimization mechanics from `PSOClientSelector` in
`federated_CICIDS_PSO.py` — data structures, swarm initialization, the
fitness function, and the position/velocity update loop (FL training-loop
integration excluded; only the historical signals consumed by the fitness
function are referenced).

## Parameters

```
NUM_PARTICLES = 20
MAX_ITER      = 10
W_MAX = 0.9, W_MIN = 0.4     // inertia weight, linearly decayed
C1 = 1.5                     // cognitive (personal-best) factor
C2 = 2.0                     // social (global-best) factor
V_MAX = 0.5                  // velocity clamp
NUM_CLASSES = 15             // C
WARMUP_ROUNDS = 5            // rounds 0..4: not enough history yet, select randomly

// per-client score sub-weights
FITNESS_WEIGHT_ACC       = 0.4   // alpha_acc
FITNESS_WEIGHT_LOSS      = 0.3   // alpha_loss
FITNESS_WEIGHT_DIVERSITY = 0.2   // alpha_div
FITNESS_WEIGHT_FRESHNESS = 0.1   // alpha_fresh

// subset-level bonus weights (inside Fitness)
DIVERSITY_BONUS_WEIGHT = 0.5   // beta_div
BALANCE_BONUS_WEIGHT   = 0.3   // beta_bal
```

| Symbol | Value | Meaning |
|:---|:---|:---|
| `w` | 0.9 → 0.4 (linear decay) | Inertia weight — controls how much of the previous velocity carries over. Large early on (global exploration), small later (local convergence). |
| `c1` | 1.5 | Cognitive factor — pulls a particle toward its own personal-best position. |
| `c2` | 2.0 | Social factor — pulls a particle toward the swarm's global-best position. |
| `r1, r2` | `random(0,1)` per dimension | K-dim random vectors, one fresh draw per dimension per update — the source of stochasticity. |
| `V_MAX` | 0.5 | Velocity clamp, prevents a particle from jumping too far in one step. |

## Data structures

| Structure | Shape | Description |
|:---|:---|:---|
| `positions` | `(NUM_PARTICLES, K)` | Weight vector `x_i` for each of the `NUM_PARTICLES` particles, each `K`-dimensional |
| `velocities` | `(NUM_PARTICLES, K)` | Velocity vector `v_i` for each particle |
| `pbest_positions` | `(NUM_PARTICLES, K)` | Each particle's own historical best position `p_i` |
| `pbest_fitness` | `(NUM_PARTICLES,)` | Each particle's own historical best fitness value |
| `gbest_position` | `(K,)` | Swarm-wide historical best position `g` |
| `gbest_fitness` | scalar | Swarm-wide best fitness value |

Every dimension of `positions`/`velocities`/`gbest_position` maps to exactly
one candidate client — there is no dimension that isn't a client's weight.

## Notation

```
K = number of candidate clients  (c_1, c_2, ..., c_K)

// Each particle's position is a K-dim vector: one weight per candidate client.
// x_i = (x_i[1], x_i[2], ..., x_i[K]),  x_i[k] = selection weight for client c_k
// v_i = (v_i[1], v_i[2], ..., v_i[K]),  velocity of particle i along each client dimension

// Client-selection operator TopN_n(x): sort x descending, keep the top n clients.
//   pi = argsort_descending(x)             // permutation of {1..K}: x[pi[0]] >= x[pi[1]] >= ... >= x[pi[K-1]]
//   TopN_n(x) = { c_pi[0], c_pi[1], ..., c_pi[n-1] }
```

Concrete example (K = 200 candidates, n = 20 to select):

```
weight vector (200-dim): [0.12, 0.87, 0.34, 0.91, 0.05, 0.67, ..., 0.76, 0.23]
                            c0    c1    c2    c3    c4    c5   ...  c198   c199

-> sort descending, take top 20: c3(0.91), c1(0.87), c198(0.76), c5(0.67), ...
-> selected clients = {c3, c1, c198, c5, ... (20 total)}
```

## Fitness function

```
// --- 1. Decode: take the n clients with the largest weights in x_i ---
//   (this is the client-selection operator TopN_n(x_i) defined above, spelled out)
function decode(x_i, n) -> S:
    pi = argsort_descending(x_i)            // pi[0] = index of largest weight, pi[1] = 2nd largest, ...
    S  = { candidate_ids[pi[0]], candidate_ids[pi[1]], ..., candidate_ids[pi[n-1]] }
    return S

// --- 2. Per-client historical sub-scores (normalized across all candidates) ---
function acc_score(c):    return cumulative_acc_improvement[c]  / max(cumulative_acc_improvement)
function loss_score(c):   return cumulative_loss_reduction[c]   / max(cumulative_loss_reduction)
function div_score(c):    return num_classes_held[c] / NUM_CLASSES
function fresh_score(c):  return 1 - exp(-0.1 * (current_round - last_participated_round[c]))

// --- 3. Per-client composite score ---
function score(c):
    return FITNESS_WEIGHT_ACC       * acc_score(c)
         + FITNESS_WEIGHT_LOSS      * loss_score(c)
         + FITNESS_WEIGHT_DIVERSITY * div_score(c)
         + FITNESS_WEIGHT_FRESHNESS * fresh_score(c)
    // e.g. score(c) = 0.4*acc_score(c) + 0.3*loss_score(c) + 0.2*div_score(c) + 0.1*fresh_score(c)

// --- 4. Fitness of a whole particle (subset-level) ---
function fitness_function(x_i, n) -> float:
    S = decode(x_i, n)

    historical_value = sum( score(c) for c in S )

    covered_classes = union( classes_held[c] for c in S )
    diversity_bonus = |covered_classes| / NUM_CLASSES

    participation = [ participation_count[c] for c in S ]
    if max(participation) > 0:
        balance_bonus = 1 / (1 + std(participation) / mean(participation))
    else:
        balance_bonus = 1.0     // nobody in S has participated yet -> perfectly balanced

    return historical_value
         + DIVERSITY_BONUS_WEIGHT * diversity_bonus
         + BALANCE_BONUS_WEIGHT   * balance_bonus
    // e.g. fitness(x_i) = sum(score(c)) + 0.5*diversity_bonus + 0.3*balance_bonus
```

## Swarm initialization

```
function init_swarm(prev_gbest):        // prev_gbest = None on the very first PSO round
    for i in 1..NUM_PARTICLES:
        x_i = [ random_uniform(0, 1) for k in 1..K ]        // weight vector over K clients
        v_i = [ random_uniform(-0.1, 0.1) for k in 1..K ]

    if prev_gbest is not None:
        // elite seeding: carry forward the previous round's best solution
        x_1 = clip(prev_gbest + gaussian_noise(mean=0, std=0.05), 0, 1)

    pbest_x = copy(positions)
    pbest_fitness = [-inf] * NUM_PARTICLES

    gbest_x       = x_1
    gbest_fitness = -inf
```

Every FL round the swarm is **reinitialized from scratch** rather than
carried over — this avoids the whole swarm prematurely collapsing onto one
solution and losing the ability to explore as the fitness landscape shifts
(history keeps accumulating). The one exception is particle 1, which is
seeded with the *previous* round's `gbest` plus a small perturbation, so the
best known solution isn't discarded entirely.

```
if current_round < WARMUP_ROUNDS:
    selected_clients = random_choice(candidate_ids, n, replace=False)
    return selected_clients          // not enough history yet for fitness to be meaningful

init_swarm(prev_gbest = gbest_x)     // otherwise, proceed to the main loop below
```

## Main loop

```
w = W_MAX - (W_MAX - W_MIN) * (progress_ratio)   // linear decay over time

for iteration in 1..MAX_ITER:

    // --- evaluate + update bests (whole-vector fitness, see "Fitness function" above) ---
    for i in 1..NUM_PARTICLES:
        fitness = fitness_function(x_i, n)          // n = number of clients to select

        if fitness > pbest_fitness[i]:
            pbest_fitness[i] = fitness
            pbest_x[i] = x_i

        if fitness > gbest_fitness:
            gbest_fitness = fitness
            gbest_x = x_i

    // --- update velocity & position, one client dimension at a time ---
    for i in 1..NUM_PARTICLES:
        for k in 1..K:                               // k-th dimension = client c_k's weight
            r1, r2 = random(), random()

            cognitive = C1 * r1 * (pbest_x[i][k] - x_i[k])
            social    = C2 * r2 * (gbest_x[k] - x_i[k])

            v_i[k] = w * v_i[k] + cognitive + social

            // --- clamp velocity to [-V_MAX, V_MAX] ---
            if v_i[k] > V_MAX:
                v_i[k] = V_MAX
            else if v_i[k] < -V_MAX:
                v_i[k] = -V_MAX

            x_i[k] = x_i[k] + v_i[k]

            // --- clip position to [0, 1] ---
            if x_i[k] > 1:
                x_i[k] = 1
            else if x_i[k] < 0:
                x_i[k] = 0

// --- client-selection weight allocation (decode gbest into selected clients) ---
g_hat = gbest_x                            // g_hat[k] = final allocated selection weight of client c_k
pi = argsort_descending(g_hat)             // g_hat[pi[0]] >= g_hat[pi[1]] >= ... >= g_hat[pi[K-1]]
selected_clients = { candidate_ids[pi[0]], candidate_ids[pi[1]], ..., candidate_ids[pi[n-1]] }

return selected_clients, g_hat, gbest_fitness
    // selected_clients: the n client IDs chosen for this FL round
    // g_hat:            full K-dim weight-allocation vector over all candidate clients
```

### What the velocity/position update is actually doing

```
Suppose client_5's weight in gbest = 0.95 (i.e. gbest selected it)
but in particle i, client_5's weight = 0.30 (not currently selected)

-> social term: C2 * r2 * (0.95 - 0.30) = positive -> velocity increases
-> after position update: 0.30 + positive_velocity -> weight goes up
-> client_5 becomes more likely to land in the next top-n

Conversely, a client with a low weight in gbest pulls particles' velocity
negative on that dimension, pushing its weight down and out of the top-n.
```

In short: a particle's "movement" is nothing more than raising the weight
of clients that look good (per `gbest`/`pbest`) and lowering the weight of
clients that don't — good client subsets emerge as a side effect of chasing
higher fitness, not from any discrete search over combinations directly.

## Comparison with classical PSO

| Aspect | Classical continuous PSO | This system |
|:---|:---|:---|
| Problem type | Continuous optimization (e.g. function extrema) | Discrete combinatorial selection (choose a client subset) |
| Encoding | Position maps directly to the objective's variables | Continuous weight vector + Top-N decode |
| Fitness | Raw objective function value | Multi-signal weighted score (historical contribution, diversity, freshness) |
| Inertia weight | Fixed, or decayed within a single run | Decayed across FL rounds (0.9 → 0.4), reset every round |
| Reinitialization | None — one swarm converges over the whole run | Swarm reinitialized every FL round, with elite retention |
| Search space | Fixed | Shifts every round as history accumulates (fitness landscape changes round to round) |

## Worked example

```
K = 200 candidate clients, n = 20 to select.

particle i's position (200-dim):
[0.12, 0.87, 0.34, 0.91, 0.05, 0.67, ..., 0.76, 0.23]
  c0    c1    c2    c3    c4    c5  ...  c198   c199

-> top-20 by weight: c3(0.91), c1(0.87), c198(0.76), c5(0.67), ...
-> selected clients: {c3, c1, c198, c5, ... (20 total)}
-> fitness = sum(score(c) for c in selected) + 0.5*diversity_bonus + 0.3*balance_bonus = 7.32

particle j picks a different 20 clients:
-> fitness = 6.85

-> particle i's plan is better -> updates pbest[i] and gbest
-> next iteration, other particles move toward particle i's direction
   (raising the weight of "good" clients, lowering the weight of "bad" ones)
```
