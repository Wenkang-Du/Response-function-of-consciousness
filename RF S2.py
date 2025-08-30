import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from tqdm import tqdm
import torch.optim as optim
import scipy.io as sio
import os
from scipy.integrate import solve_ivp

# Hyperparameter configuration
N = 128                        # Number of neurons and ECoG channels
sequence_length = 5            # Number of steps per trajectory
num_points = 1000              # Number of data points per channel used for training
learning_rate = 0.1            # Learning rate for optimizer
num_epochs = 500               # Number of training epochs
delta_t = 0.001                # Discrete time step (1 kHz)
start_idx_all = 1900000        # Starting index of data (Anesthetized stage)
sta_Anesthetized = 1450000         # Index marker for the Recovery stage
batch_size = 50                # Batch size for training
time_lenth_list = [50, 100, 150, 200]  # List of trajectory lengths to fit
lambda_reg = 1e-10             # Regularization strength

tau = 1.0                      # Time constant
T = 5.0                        # Total simulation time
dt = 0.001                     # Time step size
time = np.arange(0, T, dt)     # Time vector
time_indices = [5, 10]         # Selected time indices for analysis
delta_h_values = [0.0001, 0.0002, 0.0003, 0.0004, 0.0005]  # Perturbation magnitudes

def rnn_dynamics(t, x, tau, J, phi, h):
    dxdt = (-x + J @ phi(x) + h) / tau
    return dxdt

# φ(x)
def phi(x):
    return np.tanh(x)

# RNN dynamics (MLE)
def rnn_step(x, J):
    dx = -x + J @ np.tanh(x)
    return x + dx * dt

# MLE
def compute_mle(dynamics_fn, args=(), x0=None, delta=1e-5, dt=0.001, total_time=5.0, discard=2000):
    steps = int(total_time / dt)
    lambda_list = []
    if x0 is None:
        x = np.random.randn(N)
    else:
        x = x0.copy()

    epsilon = np.random.randn(N)
    epsilon = delta * epsilon / np.linalg.norm(epsilon)
    y = x + epsilon

    for t in range(steps):
        x_new = dynamics_fn(x, *args)
        y_new = dynamics_fn(y, *args)

        d = np.linalg.norm(y_new - x_new)
        if d < 1e-12:  
            break

        lambda_t = np.log(d / delta) / dt
        lambda_list.append(lambda_t)

        y = x_new + delta * (y_new - x_new) / d
        x = x_new

    lambda_array = np.array(lambda_list)
    mle = np.mean(lambda_array[discard:])  
    return mle

class DynamicModel(nn.Module):
    def __init__(self):
        super(DynamicModel, self).__init__()
        #self.weight = nn.Parameter(torch.rand(N, N, dtype=torch.float64))
        self.weight = nn.Parameter(torch.randn(N, N, dtype=torch.float64))


    def forward(self, trajectory):

        trajectory_point = trajectory
        reconstruct_trajectory = trajectory.clone()

        for p in range(reconstruct_trajectory.shape[2] - 1):
            current_points = trajectory_point[:, :, p]  

            next_points = (1 - delta_t) * current_points + delta_t * torch.matmul(self.weight, torch.tanh(trajectory_point[:, :, p].t())).t()

            reconstruct_trajectory[:, :, p + 1] = next_points

        return reconstruct_trajectory

ecog_Anesthetized_norm_load_path = f'c:/Users/dwkla/Desktop/MD/Session2/ecog_data_Anesthetized_norm.npy'
ecog_data_Anesthetized_norm = np.load(ecog_Anesthetized_norm_load_path)

save_dir = "c:/Users/dwkla/Desktop/MD/With L2/session2" 

for time_lenth in time_lenth_list:
    print(f"Start processing time_lenth = {time_lenth}")
    loss_list = []
    J_list = []
    Jacobian_list = [] 
    MLE_list = []

    avg_phix_list1 = []
    avg_phix_list2 = []
    avg_phix_no_list = []

    response_t1_list = []
    response_t2_list = []
    
    start_idx = start_idx_all

    for i in tqdm(range(time_lenth)):
        model = DynamicModel()
        optimizer = optim.Adam(model.parameters(), lr=0.1)
        mse_loss = nn.MSELoss()
        
        ecog_data = ecog_data_Anesthetized_norm[:, start_idx-sta_Anesthetized:start_idx-sta_Anesthetized + num_points]
        x0 = ecog_data[:, 0]
        ecog_tensor = torch.tensor(ecog_data)  
        
        input_sequences = []
        for k in range(0, num_points, sequence_length):
            input_sequences.append(ecog_tensor[:, k:k + sequence_length]) 
        
        X = torch.stack(input_sequences) 
        print(f"Shape of X: {X.shape}")
        train_dataset = TensorDataset(X, X)
        train_loader = DataLoader(train_dataset, batch_size, shuffle=False)
        
        losses = [] 
        for j in tqdm(range(num_epochs)):
            losss = 0

            for inputs, labels in train_loader:
                optimizer.zero_grad()
                outputs = model(inputs)
                l2_reg = sum((param**2).sum() for param in model.parameters())
                mse = mse_loss(outputs, labels)
                loss = mse + lambda_reg * l2_reg
                #loss = mse
                loss.backward()  
                optimizer.step() 
                losss = losss + loss.item()

            losses.append(losss)
        #print(losses)
        loss_list.append(losses)
        
        
        J = model.weight.data.clone().numpy()
        J_list.append(J)
        J_tensor = torch.tensor(J, dtype=torch.float64)
        
        # Jacobian and K
        phi_prime_x0 = 1.0 - np.tanh(x0)**2  # shape: (128,)
        D = -np.eye(N) + J * phi_prime_x0[np.newaxis, :]  
        #eigvals = np.linalg.eigvals(D)
        #pos_sum = np.sum(np.real(eigvals[np.real(eigvals) > 0]))
        Jacobian_list.append(D)
        
        # MLE
        mle_value = compute_mle(rnn_step, args=(J,), x0=x0, dt=dt, total_time=T, discard=2000)
        MLE_list.append(mle_value)
        
        avg_phix_t1_list = []
        avg_phix_t2_list = []
        
        sol = solve_ivp(rnn_dynamics, [0, T], x0, args=(tau, J, phi, np.zeros(N)), t_eval=time)
        x_no_perturbation = sol.y
        phix_no = phi(x_no_perturbation)
        avg_phix_no = np.mean(phix_no[:, time_indices[0]])
        avg_phix_no = np.full_like(delta_h_values, avg_phix_no)
        avg_phix_no_list.append(avg_phix_no)
        # response
        for delta_h in delta_h_values:
            h_perturb = np.ones(N) * delta_h  
            sol_perturb = solve_ivp(rnn_dynamics, [0, T], x0, args=(tau, J, phi, h_perturb), t_eval=time)
            x_with_perturbation = sol_perturb.y
            phix = phi(x_with_perturbation)
            avg_phix_t1 = np.mean(phix[:, time_indices[0]])
            avg_phix_t2 = np.mean(phix[:, time_indices[1]])
            avg_phix_t1_list.append(avg_phix_t1)
            avg_phix_t2_list.append(avg_phix_t2)
        
        coefficients1 = np.polyfit(delta_h_values, avg_phix_t1_list, 1)  
        slope1, intercept1 = coefficients1  
        response_t1_list.append(slope1)
        
        coefficients2 = np.polyfit(delta_h_values, avg_phix_t2_list, 1)  
        slope2, intercept2 = coefficients2    
        response_t2_list.append(slope2)
        
        avg_phix_list1.append(avg_phix_t1_list)  
        avg_phix_list2.append(avg_phix_t2_list)
        
        
        start_idx = start_idx + num_points
        

    avg_loss = np.mean(loss_list, axis=0)
    avg_phix1 = np.mean(avg_phix_list1, axis=0)
    avg_phix2 = np.mean(avg_phix_list2, axis=0)
    avg_phix_n = np.mean(avg_phix_no_list, axis=0)

    print(f"Shape of avg_loss: {np.array(avg_loss).shape}")
    print(f"Shape of J_list: {np.array(J_list).shape}")
    print(f"Shape of avg_phix1: {np.array(avg_phix1).shape}")
    print(f"Shape of avg_phix2: {np.array(avg_phix2).shape}")
    print(f"Shape of avg_phix_n: {np.array(avg_phix_n).shape}")


    loss_save_path = os.path.join(save_dir, f'loss_{time_lenth}.npy')
    np.save(loss_save_path, avg_loss)

    J_list_path = os.path.join(save_dir, f'J_{time_lenth}.npy')
    np.save(J_list_path, np.array(J_list, dtype=object))

    Jacobian_save_path = os.path.join(save_dir, f'Jacobian_{time_lenth}.npy')
    np.save(Jacobian_save_path, np.array(Jacobian_list, dtype=object))
    
    mle_save_path = os.path.join(save_dir, f'MLE_{time_lenth}.npy')
    np.save(mle_save_path, np.array(MLE_list))

    phix1_save_path = os.path.join(save_dir, f'phix1_{time_lenth}.npy')
    np.save(phix1_save_path, avg_phix1)

    response_t1_save_path = os.path.join(save_dir, f'response_t1_{time_lenth}.npy')
    np.save(response_t1_save_path, response_t1_list)

    phix2_save_path = os.path.join(save_dir, f'phix2_{time_lenth}.npy')
    np.save(phix2_save_path, avg_phix2)

    response_t2_save_path = os.path.join(save_dir, f'response_t2_{time_lenth}.npy')
    np.save(response_t2_save_path, response_t2_list)

    phix_n_save_path = os.path.join(save_dir, f'phix_n_{time_lenth}.npy')
    np.save(phix_n_save_path, avg_phix_n)
