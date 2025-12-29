import torch
from dqn_agent import DQNAgent
from top_gear_env import TopGearEnv
from utils import preprocess_obs

def play(model_path="checkpoint_ep20.pth"):
    env = TopGearEnv("config.json")

    # inicializa o agente usando o espaço de observação do ambiente
    obs_shape = env.observation_space.shape   # (stack_n, H, W)
    agent = DQNAgent(obs_shape, env.action_space.n)

    # carrega pesos treinados
    state_dict = torch.load(model_path, weights_only=True)  # mais seguro
    agent.policy.load_state_dict(state_dict)
    agent.policy.eval()

    obs, info = env.reset()
    obs = preprocess_obs(obs)

    step = 0
    total_reward = 0
    while step < 3000:  # limite de steps para teste
        action = agent.act(obs, epsilon=0.0)  # greedy, sem exploração
        obs, reward, terminated, truncated, info = env.step(action)
        obs = preprocess_obs(obs)
        total_reward += reward
        step += 1
        print(f"Step {step}, Reward {reward:.2f}, Movement {info['movement']:.2f}")

        if terminated or truncated:
            break

    print(f"Teste finalizado. Total reward: {total_reward:.2f}")

if __name__ == "__main__":
    play()