import gymnasium as gym
from stable_baselines3 import PPO
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# 1. Create the environment
# CartPole-v1: Balance a pole by moving a cart left or right
env = gym.make("CartPole-v1", render_mode="human")
observation, info = env.reset()

# episode_over = False
# total_reward = 0

# while not episode_over:
#     # Choose an action: 0 = push cart left, 1 = push cart right
#     action = env.action_space.sample()  # Random action for now - real agents will be smarter!

#     # Take the action and see what happens
#     observation, reward, terminated, truncated, info = env.step(action)

#     # reward: +1 for each step the pole stays upright
#     # terminated: True if pole falls too far (agent failed)
#     # truncated: True if we hit the time limit (500 steps)

#     total_reward += reward
#     episode_over = terminated or truncated

# print(f"Episode finished! Total reward: {total_reward}")
# env.close()
# 2. Instantiate the agent
# "MlpPolicy" stands for Multi-layer Perceptron (a standard feed-forward neural net)
model = PPO("MlpPolicy", env, verbose=1, learning_rate=0.0003)

# 3. Train the agent
# PPO will collect data, calculate advantages, and clip updates automatically
print("Training...")
model.learn(total_timesteps=10000)

# 4. Save the model
model.save("ppo_cartpole_model")

# 5. Enjoy the trained agent
obs = env.reset()
for i in range(1000):
    action, _states = model.predict(obs, deterministic=True)
    obs, reward, done, info = env.step(action)
    env.render()
    if done:
      obs = env.reset()

env.close()