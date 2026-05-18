# README - Multibeam Beamforming Optimization using PSO

## Overview

This project implements **Particle Swarm Optimization (PSO)** to optimize the phase weights of a **Uniform Linear Array (ULA)** antenna system for multibeam beamforming.

The objective is to generate a radiation pattern that combines:

- A communication beam at `0°`
- A sensing beam at `40°`

The algorithm compares multiple PSO variants:

1. Standard PSO
2. Constricted PSO
3. Superposition Initialization PSO

The program also visualizes:

- Optimized beam patterns
- MSE convergence
- Best fitness evolution

---

# Technologies Used

- NumPy
- Matplotlib
- Python 3

---

# Mathematical Background

The antenna array consists of:

- `N = 32` antenna elements
- Uniform spacing
- Steering vectors generated using phase shifts

The array response matrix is defined as:

```math
A(\theta)=e^{jkn\sin(\theta)}
```

Where:

- `k = π`
- `n` is the antenna index
- `θ` is the observation angle

The normalized power pattern is:

```math
P(\theta)=\frac{|Aw|^2}{N^2}
```

The desired pattern combines communication and sensing beams:

```math
P_{des}=P_cP_{comm}+P_sP_{sense}
```

Where:

- `Pc = 0.9`
- `Ps = 0.1`

---

# Code Explanation

## 1. Import Libraries

```python
import numpy as np
import matplotlib.pyplot as plt
```

- `numpy` is used for matrix operations and complex-number calculations.
- `matplotlib` is used for plotting graphs.

---

## 2. Initialize Parameters

```python
N = 32
num_theta = 721
theta_deg = np.linspace(-90, 90, num_theta)
```

| Variable | Description |
|---|---|
| `N` | Number of antenna elements |
| `num_theta` | Number of sampled angles |
| `theta_deg` | Angle range from -90° to 90° |

---

## 3. Create Steering Matrix

```python
k = np.pi
n = np.arange(N)

sin_theta = np.sin(np.deg2rad(theta_deg))[:, None]
A = np.exp(1j * k * n * sin_theta)
```

This generates the steering matrix of the antenna array.

---

## 4. Beam Pattern Function

```python
def get_pattern(phi):
    w = np.exp(1j * phi)
    return np.abs(A @ w) ** 2 / N ** 2
```

This function computes the antenna radiation pattern using phase vector `phi`.

---

## 5. Generate Target Beams

### Communication Beam

```python
phi_comm = k * n * np.sin(np.deg2rad(0))
P_comm = get_pattern(phi_comm)
```

### Sensing Beam

```python
theta_sense = 40
phi_sense = k * n * np.sin(np.deg2rad(theta_sense))
P_sense = get_pattern(phi_sense)
```

---

## 6. Desired Multibeam Pattern

```python
P_c = 0.9
P_s = 0.1
P_des = P_c * P_comm + P_s * P_sense
```

Creates a weighted combination:

- Strong communication beam
- Weak sensing beam

---

# Particle Swarm Optimization (PSO)

## 7. PSO Function

```python
def run_pso(init_mode='random', constricted=False):
```

This function runs the PSO optimization process.

---

## 8. PSO Parameters

```python
num_particles = 50
max_iter = 1000
```

| Parameter | Meaning |
|---|---|
| `num_particles` | Number of particles |
| `max_iter` | Maximum iterations |

---

## 9. PSO Coefficients

```python
c1 = c2 = 2.05
w_max = 0.9
w_min = 0.4
```

| Parameter | Role |
|---|---|
| `c1` | Cognitive coefficient |
| `c2` | Social coefficient |
| `w` | Inertia weight |

The inertia weight decreases over time to improve convergence.

---

## 10. Constriction Factor

```python
chi = 0.729
```

Used in Constricted PSO to stabilize velocity updates.

Velocity equation:

```math
v=\chi(wv+c_1r_1(pbest-x)+c_2r_2(gbest-x))
```

---

## 11. Initialization Modes

### Random Initialization

```python
position = np.random.uniform(0, 2*np.pi, (num_particles, N))
```

### Superposition Initialization

```python
w_des = P_c * np.exp(1j * phi_comm) + P_s * np.exp(1j * phi_sense)
```

Uses prior beam information to initialize particles closer to the desired solution.

---

## 12. Fitness Function

```python
fit = np.mean((P - P_des) ** 2)
```

Optimization objective:

```math
MSE=\frac{1}{N}\sum(P-P_{des})^2
```

The PSO minimizes the Mean Squared Error (MSE).

---

## 13. Velocity Update

```python
velocity = (
    w * velocity
    + c1 * r1 * (pbest_pos - position)
    + c2 * r2 * (gbest_pos - position)
)
```

---

## 14. Position Update

```python
position = np.mod(position + velocity, 2 * np.pi)
```

Keeps phase values inside `[0, 2π]`.

---

# Visualization

## 15. Beam Pattern Plot

```python
plt.plot(theta_deg, 10*np.log10(get_pattern(phi_pso) + 1e-6))
```

Output file:

```text
figure_3_beampattern.png
```

---

## 16. MSE Convergence Plot

```python
plt.semilogy(mse_pso)
```

Output file:

```text
figure_4_1_mse.png
```

---

## 17. Best Fitness Evolution

```python
np.minimum.accumulate(mse_pso)
```

Output file:

```text
figure_4_2_best_fitness.png
```

---

# How to Run

## Install Dependencies

```bash
pip install numpy matplotlib
```

## Run Program

```bash
python main.py
```

---

# Output Files

| File | Description |
|---|---|
| `figure_3_beampattern.png` | Optimized beam pattern |
| `figure_4_1_mse.png` | MSE convergence comparison |
| `figure_4_2_best_fitness.png` | Best fitness evolution |

---

# Project Structure

```text
project/
│
├── main.py
├── f