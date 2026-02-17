#another open source open ai gym compadable envs with build in agents
# pybullet was used in video with openai gym but I am going to use an Gymnasium alternative and debug any problems
import gymnasium as gym
import gymnasium_robotics
import numpy as np
from SAC import SACAgent as Agent
import matplotlib.pyplot as plt

env = gym.make("InvertedPendulum-v5")


agent = Agent(input_dims=env.observation_space.shape[0], 
               env=env, n_actions=env.action_space.shape[0])
n_games = 250

best_score = -np.inf
score_hist = []
load_checkpoint = False

if load_checkpoint:
    agent.load_models()
    env.render(mode="human")

for i in range(n_games):
    obs = env.reset()
    obs = obs[0]
    score = 0
    done = False

  

    while not done:
        action = agent.choose_action(obs)
        new_obs, reward, done, info, _ = env.step(action)
        
        score += reward
        agent.remember(obs, action, reward, new_obs, done)
        if not load_checkpoint:
            agent.learn()
        obs = new_obs
    
    score_hist.append(score)
    avg_score = np.mean(score_hist[-100:])

    if avg_score > best_score:
        best_score = avg_score
        if not load_checkpoint:
            agent.save_models()
    print(f"episode: {i};  score: {score:.1f}; average score: {avg_score:.1f}")

if not load_checkpoint:
    x = [i+1 for i in range(n_games)]
    plt.plot(x, score_hist)
plt.show()