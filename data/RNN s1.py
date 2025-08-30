import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from tqdm import tqdm
import torch.optim as optim
import scipy.io as sio
import os

# Hyperparameter configuration
N = 128                  # Number of neurons and ECoG channels
sequence_length = 5      # Number of steps per trajectory
num_points = 2000        # Number of data points per channel used for training
learning_rate = 0.1      # Learning rate for optimizer
num_epochs = 500         # Number of training epochs
delta_t = 0.001          # Discrete time step (1 kHz)
start_idx = 1900000      # Starting index of data (Awake Eyes Opened stage)
batch_size = 50          # Batch size for training

sta_Awake = 1000000      # Index marker for the Awake stage
lambda_reg = 1e-10       # Regularization strength
 
# load data
ecog_Awake_norm_load_path = f'c:/Users/dwkla/Desktop/MD/Session1/ecog_data_Awake_norm.npy'
ecog_data_Awake_norm = np.load(ecog_Awake_norm_load_path)
ecog_data = ecog_data_Awake_norm[:, start_idx-sta_Awake:start_idx-sta_Awake + num_points]
print(f"Normalized Awake Shape: {ecog_data.shape}")

save_dir = "c:/Users/dwkla/Desktop/MD/Session1" 
ecog_save_path = os.path.join(save_dir, f'ecog_data_s1_{start_idx/1000}.npy')
np.save(ecog_save_path, ecog_data)

ecog_tensor = torch.tensor(ecog_data)  


input_sequences = []
for i in range(0, num_points, sequence_length):
    input_sequences.append(ecog_tensor[:, i:i + sequence_length]) 
    
X = torch.stack(input_sequences) 
print(f"Shape of X: {X.shape}")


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

model = DynamicModel()
optimizer = optim.Adam(model.parameters(), lr=0.1)

losses = []
weight_losses = []
mse_loss = nn.MSELoss()

train_dataset = TensorDataset(X, X)
train_loader = DataLoader(train_dataset, batch_size, shuffle=False)

for j in tqdm(range(num_epochs)):
    losss = 0

    for inputs, labels in train_loader:
        optimizer.zero_grad()
        outputs = model(inputs)
        l2_reg = sum((param**2).sum() for param in model.parameters())
        mse = mse_loss(outputs, labels)
        loss = mse + lambda_reg * l2_reg
        loss.backward()  
        optimizer.step()  
        losss = losss + loss.item()

    losses.append(losss)
    #weight_losses.append(np.mean((model.weight.data.clone().numpy() - J) ** 2))
print(losses)


j_save_path = os.path.join(save_dir, f'J_study_s1_{start_idx/1000}.npy')
np.save(j_save_path, model.weight.data.clone().numpy())

fig, ax1 = plt.subplots()
ax1.plot(losses, color='r', label='Training Error', linewidth=2)
ax1.axhline(y=losses[-1], color='b', linestyle='--', linewidth=1.5, label=f'Final Loss = {losses[-1]:.6f}')
plt.title('AwakeEyesOpened', fontsize=20)
ax1.set_xlabel('Epoch', fontsize=20)  
ax1.set_ylabel('Training Error', fontsize=20)  
ax1.tick_params(axis='y', labelsize=20)  
ax1.tick_params(axis='x', labelsize=20)
ax1.legend(fontsize=20)
plt.tight_layout()
error_save_path = os.path.join(save_dir, f'error_s1_{start_idx/1000}.pdf')
#fig.savefig(error_save_path)
plt.show()

J = np.load(j_save_path) 
J_tensor = torch.tensor(J, dtype=torch.float64)
print(f"Shape of : {J_tensor.shape}")

#  Distribution of J
J_flattened = J.flatten()  
print(f"Shape of : {J_flattened.shape}")
plt.figure(figsize=(8, 6))
plt.hist(J_flattened, bins=60, color='skyblue', edgecolor='black', alpha=0.7, density=True)
plt.title(f'Distribution of J(AwakeEyesOpened_{start_idx/1000})', fontsize=20)
plt.xlabel('Value', fontsize=20)
plt.ylabel('Density', fontsize=20)  
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tick_params(axis='x', labelsize=20)  
plt.tick_params(axis='y', labelsize=20)  
plt.tight_layout()
J_save_path = os.path.join(save_dir, f'J_histogram_normalized_s1_{start_idx/1000}.pdf')
#plt.savefig(J_save_path)
#plt.savefig('J_histogram_normalized.pdf')
plt.show()

x = ecog_tensor[:, :-1]  
x0 = ecog_tensor[:, 0].clone()
x_test = ecog_tensor[:, 1:] 
print(f"Shape of x: {x.shape}")  

# Check the fitted dynamics
steps = 15000
trajectory = torch.zeros((128, steps), dtype=torch.float64)
trajectory[:, 0] = x0
for t in range(1, steps):
    x_prev = trajectory[:, t-1]
    x_next = x_prev - delta_t * x_prev + delta_t * torch.matmul(J_tensor, torch.tanh(x_prev))
    trajectory[:, t] = x_next

trajectory_np = trajectory.numpy()
import matplotlib.pyplot as plt

plt.figure(figsize=(10, 6))
plt.plot(trajectory_np.T[:, :10])  
plt.xlabel("Time step")
plt.ylabel("Activity")
plt.title("RNN dynamics from x0")
plt.show()


predicted_x = x - delta_t * x + delta_t * torch.matmul(J_tensor, torch.tanh(x))
original_data = x_test.numpy()  
predicted_data = predicted_x.numpy()  


save_dir = os.path.dirname(os.path.abspath(__file__)) 
save_path = os.path.join(save_dir, f'original_predicted_s1_{start_idx/1000}.npz')

np.savez_compressed(save_path, original=original_data, predicted=predicted_data)

print(f"Original and predicted data saved to: {save_path}")

fig, axes = plt.subplots(3, 5, figsize=(15, 6))  
axes = axes.flatten()  

for i in range(15):  
    ax = axes[i]
    ax.plot(original_data[i], label='Original Data', linestyle='-', linewidth=1)
    ax.plot(predicted_data[i], label='Predicted Data', linestyle='-', linewidth=1)
    #ax.set_title(f'Channel {i + 1}', fontsize=14)
    #ax.set_xlabel('Time Steps', fontsize=12)
    #ax.set_ylabel('Amplitude', fontsize=12)
    ax.tick_params(axis='both', labelsize=10)
    ax.grid(True)

    if i == 0:  
        ax.legend(fontsize=10)


plt.tight_layout()
dynamic_save_path = os.path.join(save_dir, f'original_vs_predicted_15channels_s1_{start_idx/1000}.pdf')
#fig.savefig(dynamic_save_path)
plt.show()



