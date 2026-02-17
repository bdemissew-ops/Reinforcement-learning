#version 2 ppo

from PPO import normal_PPO_continious as PPO
import gymnasium as gym
import gymnasium_robotics
import numpy as np
import matplotlib.pyplot as plt



total_time_steps = int(6e6) 
# 6 million timesteps took 7 hours with no improvement on google collab

n_games = (total_time_steps // 50)

steps_before_update = 2048




load_checkpoint = False
if load_checkpoint:
    env = gym.make("FetchPickAndPlaceDense-v4", render_mode="human")
else: 
    env = gym.make("FetchPickAndPlaceDense-v4")


ppo = PPO(obs_dim=env.observation_space["desired_goal"].shape[0] + env.observation_space["observation"].shape[0] + env.observation_space["achieved_goal"].shape[0],
            n_actions=env.action_space.shape[0], batch_size=1024)

best_score = -np.inf
score_hist = []
if load_checkpoint:
    ppo.load_models()

learn_iters = 0
avg_score = 0
n_steps = 0
for i in range(n_games):
    obs, _ = env.reset()
    obs = np.concatenate( [obs['observation'],
                        obs['desired_goal'],
                        obs['achieved_goal']])
    done = False
    score = 0

    while not done:
        action, prob, val = ppo.choose_action(obs)
        action_np = action.detach().cpu().numpy().astype(np.float32)#FUN FACT USING np.array(actions) LEADS TO THE ACTOR OUTPUTS EXPLOIDING FOR REASONS BEYOND ME
        #WORKS BC OF THE SPECIAL GRACE OF GOD
        new_obs, reward, terminated, truncated, info  = env.step(action_np)
        done = terminated or truncated
        score += reward

        new_obs = np.concatenate([
            new_obs["observation"],
            new_obs["desired_goal"],
            new_obs["achieved_goal"]
        ])

        ppo.remember(obs, action, prob, val, reward, done)

        obs = new_obs  
        n_steps += 1   

        if n_steps > 0 and n_steps % steps_before_update == 0 and not load_checkpoint:
            ppo.learn()
            learn_iters += 1
        

    score_hist.append(score)
    avg_score = np.mean(score_hist[-100:])
    if avg_score > best_score and len(score_hist) >= 100:
        best_score = avg_score
        if not load_checkpoint:
            ppo.save_models()
        print(f"episode: {i};  score: {score:.1f}; average score: {avg_score:.1f}; timesteps: {n_steps}; times learn() was called: {learn_iters}")

if not load_checkpoint:
    x = [i+1 for i in range(n_games)]
    plt.plot(x, score_hist)
    plt.savefig("ppo_FetchPickAndPlaceDense-v4 rewards graph")
