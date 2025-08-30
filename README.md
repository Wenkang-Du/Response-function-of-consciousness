# Response Function as a Quantitative Measure of Consciousness in Brain Dynamics

This repository contains the code for the study **“Response function as a quantitative measure of consciousness in brain dynamics”**. The project analyzes ECoG data from monkeys and calculates the response function and other related physical quantities to quantify different consciousness states.

## Repository Structure


## Description of Key Scripts

- **RF_S1.py / RF_S2.py / RF_S3.py**  
  These scripts fit the monkey brain data in the **wakefulness**, **anesthesia**, and **recovery** stages, respectively. They calculate the **response function** and other related physical quantities that help quantify the state of consciousness.

- **J_vision.py**  
  Provides visualizations of the learned weight matrices to inspect network connectivity patterns.

- **Data folder**  
  Contains scripts for reading and preprocessing raw ECoG data as well as 1-second segment fits for each stage.  
  **Note:** To run the scripts, you need to download the raw data from [Neurotycho dataset](https://neurotycho.org/expdatalist/listview?task=78).

## Requirements

- Python 3.8+  
- NumPy  
- SciPy  
- Matplotlib  
- Pandas  

Install dependencies using pip:

```bash
pip install numpy scipy matplotlib pandas
