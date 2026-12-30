import numpy as np
import scipy as sp
from scipy.io import loadmat
import matplotlib.pyplot as plt

g = 9.80665
sigma_noise = 0.024
observations_per_direction = 30
num_directions = 25
num_MC = 500

eta_file = loadmat(r"C:\Users\L3PyT\OneDrive\Desktop\Anthony\Uni\MSc\E&D\Project\accel_data (2)\Eta.mat")
theta_true_file = loadmat(r"C:\Users\L3PyT\OneDrive\Desktop\Anthony\Uni\MSc\E&D\Project\accel_data (2)\Theta.mat")
measurements_file = loadmat(r"C:\Users\L3PyT\OneDrive\Desktop\Anthony\Uni\MSc\E&D\Project\accel_data (2)\Measurements.mat")

eta = eta_file['Eta'].flatten().reshape(25,2)
theta_true = theta_true_file['Theta']
measurements_noisy = measurements_file['Noisy_Neasurements']

u = g*np.array([-np.sin(eta[:,0]), np.cos(eta[:,0])*np.sin(eta[:,1]), np.cos(eta[:,0])*np.cos(eta[:,1])])
Hx = np.column_stack([u[0,:], u[1,:], u[2,:], np.ones(num_directions)])
Hy = np.column_stack([u[1,:], u[2,:], np.ones(num_directions)])
Hz = np.column_stack([u[2,:], np.ones(num_directions)])

H = sp.linalg.block_diag(Hx, Hy, Hz)
rmse = np.zeros((observations_per_direction,9))
theta_true = theta_true.reshape((9,1))
for observation in range(1,observations_per_direction+1):
    H_observations = np.repeat(H,observation, axis=0)
    y = measurements_noisy[:, :, :observation, :].transpose(1, 3, 2, 0)
    y = y.reshape(3 * num_directions * observation, num_MC)
    x_estimate = sp.linalg.lstsq(H_observations,y)[0]
    theta_estimate = np.array([x_estimate[0, :],
                      x_estimate[4, :],
                      x_estimate[7, :],
                      x_estimate[1, :] / x_estimate[0, :],
                      ((x_estimate[1, :] * x_estimate[5, :]) / (x_estimate[0, :] * x_estimate[4, :])) - (
                                  x_estimate[2, :] / x_estimate[0, :]),
                      x_estimate[5, :] / x_estimate[4, :],
                      x_estimate[3, :],
                      x_estimate[6, :],
                      x_estimate[8, :]])

    rmse[observation-1,:] = np.sqrt(np.mean((theta_estimate - theta_true)**2, axis=1))

theta_mean = theta_estimate.mean(axis=1)
theta_std = theta_estimate.std(axis=1, ddof=1)

param_names = ["kx", "ky", "kz", "a_yz", "a_zy", "a_zx", "bx", "by", "bz"]
for name, true, mean, std in zip(param_names, theta_true.flatten(), theta_mean, theta_std):
    print(f"{name:5s}  true: {true: .4f}  mean: {mean: .4f}  std: {std: .5f}")

N = np.arange(1, observations_per_direction + 1)
rmse_reshaped = rmse.reshape(observations_per_direction, 3, 3)

titles = ["Scale factors", "Misalignment angles", "Biases"]
ylabels = ["RMSE [-]", "RMSE [rad]", "RMSE [m/s²]"]
names = [[r"$k_x$", r"$k_y$", r"$k_z$"],
         [r"$\alpha_{yz}$", r"$\alpha_{zy}$", r"$\alpha_{zx}$"],
         [r"$b_x$", r"$b_y$", r"$b_z$"]]

fig, ax = plt.subplots(1, 3, figsize=(14, 4))
for i in range(3):
    for j in range(3):
        ax[i].plot(N, rmse_reshaped[:, i, j], label=names[i][j])
    ax[i].set_title(titles[i])
    ax[i].set_xlabel("Number of samples N")
    ax[i].set_ylabel(ylabels[i])
    ax[i].grid(True)
    ax[i].legend()

fig.tight_layout()
plt.show()