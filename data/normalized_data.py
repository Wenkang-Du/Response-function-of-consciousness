import numpy as np
import matplotlib.pyplot as plt
import os

# start and end point
sta_Awake = 1000000
end_Awake = 2300000

sta_Anesthetized = 1450000
end_Anesthetized = 2550000

sta_Recovery = 1450000
end_Recovery = 1850000

# Awake 
ecog_Awake_load_path = f'c:/Users/dwkla/Desktop/MD/Session1/ecog_data_Awake.npy'
ecog_data_Awake0 = np.load(ecog_Awake_load_path)
ecog_data_Awake = ecog_data_Awake0[:, sta_Awake:end_Awake]
print(f"Shape: {ecog_data_Awake.shape}")


#Anesthetized 
ecog_Anesthetized_load_path = f'c:/Users/dwkla/Desktop/MD/Session2/ecog_data_Anesthetized.npy'
ecog_data_Anesthetized0 = np.load(ecog_Anesthetized_load_path)
ecog_data_Anesthetized = ecog_data_Anesthetized0[:, sta_Anesthetized:end_Anesthetized]
print(f"Shape: {ecog_data_Anesthetized.shape}")

# Recovery 
ecog_Recovery_load_path = f'c:/Users/dwkla/Desktop/MD/Session3/ecog_data_Recovery.npy'
ecog_data_Recovery0 = np.load(ecog_Recovery_load_path)
ecog_data_Recovery = ecog_data_Recovery0[:, sta_Recovery:end_Recovery]
print(f"Shape: {ecog_data_Recovery.shape}")

# Normalized
mean_Awake = np.mean(ecog_data_Awake, axis=1, keepdims=True)
std_Awake = np.std(ecog_data_Awake, axis=1, keepdims=True)

mean_Anesthetized = np.mean(ecog_data_Anesthetized, axis=1, keepdims=True)
std_Anesthetized = np.std(ecog_data_Anesthetized, axis=1, keepdims=True)

mean_Recovery = np.mean(ecog_data_Recovery, axis=1, keepdims=True)
std_Recovery = np.std(ecog_data_Recovery, axis=1, keepdims=True)

# std_Awake[std_Awake == 0] = 1e-8  

# Z-score normalized
ecog_data_Awake_norm = (ecog_data_Awake - mean_Awake) / std_Awake
ecog_data_Anesthetized_norm = (ecog_data_Anesthetized - mean_Anesthetized) / std_Anesthetized
ecog_data_Recovery_norm = (ecog_data_Recovery - mean_Recovery) / std_Recovery

# data save
save_dir1 = "c:/Users/dwkla/Desktop/MD/Session1" 
ecog_Awake_norm_save_path = os.path.join(save_dir1, f'ecog_data_Awake_norm.npy')
np.save(ecog_Awake_norm_save_path, ecog_data_Awake_norm)

save_dir2 = "c:/Users/dwkla/Desktop/MD/Session2" 
ecog_Anesthetized_norm_save_path = os.path.join(save_dir2, f'ecog_data_Anesthetized_norm.npy')
np.save(ecog_Anesthetized_norm_save_path, ecog_data_Anesthetized_norm)

save_dir3 = "c:/Users/dwkla/Desktop/MD/Session3" 
ecog_Recovery_norm_save_path = os.path.join(save_dir3, f'ecog_data_Recovery_norm.npy')
np.save(ecog_Recovery_norm_save_path, ecog_data_Recovery_norm)


num_channels = 5
sampling_rate = 1000  
time_points = ecog_data_Awake_norm.shape[1]
#time_points = ecog_data_Anesthetized_norm.shape[1]
#time_points = ecog_data_Recovery_norm.shape[1]

time_axis1 = np.arange(time_points) / sampling_rate  
time_axis = time_axis1 + sta_Awake/1000
#time_axis = time_axis1 + sta_Anesthetized/1000
#time_axis = time_axis1 + sta_Recovery/1000


fig, axs = plt.subplots(num_channels, 1, figsize=(8, 10), sharex=True)
start_channel = 0

for i in range(num_channels):
    axs[i].plot(time_axis, ecog_data_Awake_norm[i+start_channel, :], label=f'Channel {i+1+start_channel}')
    #axs[i].plot(time_axis, ecog_data_Anesthetized_norm[i+start_channel, :], label=f'Channel {i+1+start_channel}')
    #axs[i].plot(time_axis, ecog_data_Recovery_norm[i+start_channel, :], label=f'Channel {i+1+start_channel}')
    axs[i].set_ylabel(f'Ch {i+1+start_channel}')
    axs[i].tick_params(axis='x', labelsize=10)
    axs[i].legend(loc="upper right")
    axs[i].grid(True)

plt.xlabel("Time (s)")
x_ticks = [sta_Awake/1000, end_Awake/1000]
#x_ticks = [sta_Anesthetized/1000, end_Anesthetized/1000]
#x_ticks = [sta_Recovery/1000, end_Recovery/1000]
plt.xticks(x_ticks)
plt.suptitle("ECoG Data session 1: random 5 Channels", fontsize=16)
plt.tight_layout(rect=[0, 0, 1, 0.95])  
plt.show()



