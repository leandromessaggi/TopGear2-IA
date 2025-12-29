import torch

def preprocess_obs(obs):
    # obs vem como (stack_n, H, W)
    obs = torch.tensor(obs, dtype=torch.float32)
    # garante formato (1, stack_n, H, W)
    if obs.ndim == 3:
        obs = obs.unsqueeze(0)
    elif obs.ndim == 4 and obs.shape[0] == 1:
        # já está no formato certo
        pass
    else:
        raise ValueError(f"Formato inesperado de obs: {obs.shape}")
    return obs