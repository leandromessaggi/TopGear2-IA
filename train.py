import torch
from dqn_agent import DQNAgent
from top_gear_env import TopGearEnv
from utils import preprocess_obs

def train():
    env = TopGearEnv("config.json")

    # inicializa agente usando o espaço de observação
    obs_shape = env.observation_space.shape
    agent = DQNAgent(obs_shape, env.action_space.n)

    episodes = 1000
    for ep in range(episodes):
        obs, info = env.reset()
        obs = preprocess_obs(obs)
        total_reward = 0
        step = 0

        while True:
            action = agent.act(obs)
            s2, reward, terminated, truncated, info = env.step(action)
            s2 = preprocess_obs(s2)
            agent.store(obs, action, reward, s2, terminated)
            loss = agent.update(batch_size=32)

            obs = s2
            total_reward += reward
            step += 1

            if step % 200 == 0:
                print(f"Ep {ep} Step {step} Reward {total_reward:.2f} "
                      f"Eps {agent.epsilon:.2f} Loss {loss:.4f}")

            if terminated or truncated:
                print(f"Episode {ep} finished. Total reward: {total_reward:.2f}")
                break

        if ep % 10 == 0:
            torch.save(agent.policy.state_dict(), f"checkpoint_ep{ep}.pth")
            print(f"Checkpoint salvo: checkpoint_ep{ep}.pth")

if __name__ == "__main__":
    train()