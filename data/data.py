import matplotlib.pyplot as plt
import numpy as np
import torch
import scipy.io as sio
import os

N = 128  

# Awake 
ecog_data_Awake = []
for i in range(1, N + 1):
    mat_data1 = sio.loadmat(f'c:/Users/dwkla/Desktop/MD/Session1/ECoG_ch{i}.mat')
    channel_data1 = mat_data1[f'ECoGData_ch{i}'].flatten()
    ecog_data_Awake.append(channel_data1)

save_dir1 = "c:/Users/dwkla/Desktop/MD/Session1" 
ecog_data_Awake = np.array(ecog_data_Awake)
ecog_Awake_save_path = os.path.join(save_dir1, f'ecog_data_Awake.npy')
np.save(ecog_Awake_save_path, ecog_data_Awake)

#Anesthetized 
ecog_data_Anesthetized = []
for i in range(1, N + 1):
    mat_data2 = sio.loadmat(f'c:/Users/dwkla/Desktop/MD/Session2/ECoG_ch{i}.mat')
    channel_data2 = mat_data2[f'ECoGData_ch{i}'].flatten()
    ecog_data_Anesthetized.append(channel_data2)

save_dir2 = "c:/Users/dwkla/Desktop/MD/Session2" 
ecog_data_Anesthetized = np.array(ecog_data_Anesthetized)
ecog_Anesthetized_save_path = os.path.join(save_dir2, f'ecog_data_Anesthetized.npy')
np.save(ecog_Anesthetized_save_path, ecog_data_Anesthetized)

# Recovery 
ecog_data_Recovery = []
for i in range(1, N + 1):
    mat_data3 = sio.loadmat(f'c:/Users/dwkla/Desktop/MD/Session3/ECoG_ch{i}.mat')
    channel_data3 = mat_data3[f'ECoGData_ch{i}'].flatten()
    ecog_data_Recovery.append(channel_data3)

save_dir3 = "c:/Users/dwkla/Desktop/MD/Session3" 
ecog_data_Recovery = np.array(ecog_data_Recovery)
ecog_save_path = os.path.join(save_dir3, f'ecog_data_Recovery.npy')
np.save(ecog_save_path, ecog_data_Recovery)


"""
num_channels = 5
sampling_rate = 1000  
#time_points = ecog_data_Awake.shape[1]
time_points = ecog_data_Anesthetized.shape[1]
#time_points = ecog_data_Recovery.shape[1]
time_axis = np.arange(time_points) / sampling_rate  

fig, axs = plt.subplots(num_channels, 1, figsize=(8, 10), sharex=True)
start_channel = 0

for i in range(num_channels):
    #axs[i].plot(time_axis, ecog_data_Awake[i+start_channel, :], label=f'Channel {i+1+start_channel}')
    axs[i].plot(time_axis, ecog_data_Anesthetized[i+start_channel, :], label=f'Channel {i+1+start_channel}')
    #axs[i].plot(time_axis, ecog_data_Recovery[i+start_channel, :], label=f'Channel {i+1+start_channel}')
    axs[i].set_ylabel(f'Ch {i+1+start_channel}')
    axs[i].tick_params(axis='x', labelsize=10)
    axs[i].legend(loc="upper right")
    axs[i].grid(True)

plt.xlabel("Time (s)")
plt.suptitle("ECoG Data session 3: random 5 Channels", fontsize=16)
plt.tight_layout(rect=[0, 0, 1, 0.95])  
plt.show()
"""