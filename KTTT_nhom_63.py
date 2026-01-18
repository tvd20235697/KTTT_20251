import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

N = 32
num_theta = 721
theta_deg = np.linspace(-90, 90, num_theta)
k = np.pi
n = np.arange(N)

sin_theta = np.sin(np.deg2rad(theta_deg))[:, None]
A = np.exp(1j * k * n * sin_theta)

def get_pattern(phi):
    w = np.exp(1j * phi)
    return np.abs(A @ w) ** 2 / N ** 2

phi_comm = k * n * np.sin(np.deg2rad(0))
P_comm = get_pattern(phi_comm)

theta_sense = 40
phi_sense = k * n * np.sin(np.deg2rad(theta_sense))
P_sense = get_pattern(phi_sense)

P_c = 0.9
P_s = 0.1
P_des = P_c * P_comm + P_s * P_sense

def run_pso(init_mode='random', constricted=False):
    num_particles = 50
    max_iter = 1000

    c1 = c2 = 2.05
    w_max = 0.9
    w_min = 0.4

    chi = 0.729
    if init_mode == 'superposition':
        w_des = P_c * np.exp(1j * phi_comm) + P_s * np.exp(1j * phi_sense)
        phi_init = np.angle(w_des)
        position = np.tile(phi_init, (num_particles, 1))
        position += np.random.uniform(-np.pi/4, np.pi/4, position.shape)
    else:
        position = np.random.uniform(0, 2*np.pi, (num_particles, N))
        position[0] = np.mod(phi_comm, 2*np.pi)

    position = np.mod(position, 2*np.pi)
    velocity = np.zeros_like(position)

    pbest_pos = position.copy()
    pbest_fit = np.full(num_particles, np.inf)
    gbest_pos = None
    gbest_fit = np.inf

    best_mse = []

    for it in range(max_iter):

        for i in range(num_particles):
            P = get_pattern(position[i])
            fit = np.mean((P - P_des) ** 2)

            if fit < pbest_fit[i]:
                pbest_fit[i] = fit
                pbest_pos[i] = position[i].copy()

            if fit < gbest_fit:
                gbest_fit = fit
                gbest_pos = position[i].copy()

        best_mse.append(gbest_fit)

        w = w_max - (w_max - w_min) * it / max_iter

        r1 = np.random.rand(num_particles, N)
        r2 = np.random.rand(num_particles, N)

        velocity = (
                w * velocity
                + c1 * r1 * (pbest_pos - position)
                + c2 * r2 * (gbest_pos - position)
        )

        if constricted:
            velocity = chi * velocity

        position = np.mod(position + velocity, 2 * np.pi)

    return gbest_pos, best_mse

phi_pso, mse_pso = run_pso()
phi_con, mse_con = run_pso(constricted=True)
phi_sup, mse_sup = run_pso(init_mode='superposition')

plt.figure(figsize=(8, 5))
plt.plot(theta_deg, 10*np.log10(get_pattern(phi_pso) + 1e-6), label='Optimized PSO')
plt.plot(theta_deg, 10*np.log10(P_des + 1e-6), '--', label='Desired Pattern')

plt.xlabel('Angle (deg)')
plt.ylabel('Normalized Power (dB)')
plt.title('Optimized Multibeam Pattern (Standard PSO)')
plt.legend()
plt.grid(True)

plt.savefig('figure_3_beampattern.png', dpi=300)
plt.show()

plt.figure(figsize=(8, 5))
plt.semilogy(mse_pso, label='Standard PSO')
plt.semilogy(mse_con, label='Constricted PSO')
plt.semilogy(mse_sup, label='Superposition Init PSO')

plt.xlabel('Iteration')
plt.ylabel('Mean Squared Error')
plt.title('MSE Convergence Comparison')
plt.legend()
plt.grid(True, which='both')

plt.savefig('figure_4_1_mse.png', dpi=300)
plt.show()

plt.figure(figsize=(8, 5))
plt.semilogy(np.minimum.accumulate(mse_pso), label='Standard PSO')
plt.semilogy(np.minimum.accumulate(mse_con), label='Constricted PSO')
plt.semilogy(np.minimum.accumulate(mse_sup), label='Superposition Init PSO')

plt.xlabel('Iteration')
plt.ylabel('Best Fitness')
plt.title('Best Fitness Evolution')
plt.legend()
plt.grid(True, which='both')

plt.savefig('figure_4_2_best_fitness.png', dpi=300)
plt.show()