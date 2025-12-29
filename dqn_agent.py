import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque

# Rede QNet
class QNet(nn.Module):
    def __init__(self, in_channels=4, num_actions=7):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1), nn.ReLU()
        )
        # Ajuste conforme saída da conv (64 * 7 * 11 = 4928)
        self.fc = nn.Sequential(
            nn.Linear(4928, 512), nn.ReLU(),
            nn.Linear(512, num_actions)
        )

    def forward(self, x):
        # Entrada já vem normalizada pelo preprocess_obs
        x = self.conv(x)
        x = torch.flatten(x, 1)
        return self.fc(x)

# Agente DQN
class DQNAgent:
    def __init__(self, obs_shape, num_actions, gamma=0.99, lr=1e-4,
                 epsilon_start=1.0, epsilon_end=0.1, epsilon_decay=10000,
                 buffer_size=50000):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.policy = QNet(in_channels=obs_shape[0], num_actions=num_actions).to(self.device)
        self.target = QNet(in_channels=obs_shape[0], num_actions=num_actions).to(self.device)
        self.target.load_state_dict(self.policy.state_dict())
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)

        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.steps_done = 0

        self.memory = deque(maxlen=buffer_size)

    def act(self, obs, epsilon=None):
        if epsilon is None:
            epsilon = self.epsilon
        if random.random() < epsilon:
            return random.randrange(self.policy.fc[-1].out_features)
        obs = obs.to(self.device)
        with torch.no_grad():
            q_values = self.policy(obs)
        return int(torch.argmax(q_values, dim=1).item())

    def store(self, s, a, r, s2, done):
        self.memory.append((s, a, r, s2, done))

    def update(self, batch_size=32):
        if len(self.memory) < batch_size:
            return 0.0

        batch = random.sample(self.memory, batch_size)
        s, a, r, s2, d = zip(*batch)

        s = torch.cat(s).to(self.device)      # cada obs já tem (1, C, H, W), concatena no batch
        s2 = torch.cat(s2).to(self.device)
        a = torch.tensor(a, dtype=torch.int64, device=self.device).unsqueeze(1)
        r = torch.tensor(r, dtype=torch.float32, device=self.device).unsqueeze(1)
        d = torch.tensor(d, dtype=torch.float32, device=self.device).unsqueeze(1)

        q = self.policy(s).gather(1, a)
        with torch.no_grad():
            q_next = self.target(s2).max(1)[0].unsqueeze(1)
            q_target = r + self.gamma * q_next * (1 - d)

        loss = nn.MSELoss()(q, q_target)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # Atualiza epsilon
        self.steps_done += 1
        self.epsilon = max(self.epsilon_end,
                           self.epsilon - (1.0 - self.epsilon_end) / self.epsilon_decay)

        # Atualiza rede alvo periodicamente
        if self.steps_done % 1000 == 0:
            self.target.load_state_dict(self.policy.state_dict())

        return loss.item()