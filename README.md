# Experiments

Each experiment is organized in a separate folder.

## Directory Structure

- `OU/` – Ornstein–Uhlenbeck experiments  
- `GMM/` – Gaussian Mixture Model experiments  

Each experiment folder contains its own `configs/` directory with the relevant configuration files.

## How to Run

1. Navigate to the desired experiment folder:
   ```bash
   cd OU
   ```
   or
   ```bash
   cd GMM
   ```

2. (Optional) Modify the appropriate configuration file inside the folder’s `configs/` directory to set the relevant parameters.

3. Run the experiment:

   - **Adjoint Matching (AM)**
     ```bash
     python run_adam.py
     ```

   - **Fisher Adjoint Matching (FAM)**
     ```bash
     python run_ngd.py
     ```
