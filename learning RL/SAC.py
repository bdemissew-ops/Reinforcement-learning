from collections import deque
import random

import pprint
import torch
import torch.nn as nn
from torch.distributions import Normal
import numpy as np
import torch.optim as optim
from pathlib import Path
import os
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# rip to what ever pc has to run this
# update: mine

# since I was learn from an old reference my code is out of data so I will need to debug it to fix it

# amount of times failed to run: 38




# reference: https://www.youtube.com/watch?v=ioidsRlf79o - great vid 
# https://www.geeksforgeeks.org/machine-learning/on-policy-vs-off-policy-methods-reinforcement-learning/

# SAC is an off policy: "Learn from a different strategy (potentially better or more informed) than what you're currently using."
# aka the model is not learning from what it is currently doing but rather a stratagy based on past experiences or even hypothetical events
# I like this phrase best: "Now, Suppose you're watching videos of people riding bikes and learning from their experiences, not just your own. In RL, off-policy methods allow the algorithm to learn from a different policy than the one it is currently using. This means the algorithm can learn from past experiences or even from hypothetical situations. This approach is often more flexible and efficient."
# Basically off policy due to trying to learn off a another done stratagy allows for faster but also flexable learning with the weakness of high varience comparied to on policy methods


class HindsightExperienceReplay:
    def __init__(
        self, state_dim, action_dim, buffer_size, batch_size, env, k=4):
        self.env = env
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.buffer_size = buffer_size
        self.batch_size = batch_size
        self.buffer = deque(maxlen=buffer_size)

        self.episode_buffer = []

        self.k = k

        self.goal_dim = env.observation_space["desired_goal"].shape[0]
# --------------------------------------------------------------------------------------------------------------------------------------- 

    # --------------------------------------------------------------------------------------------------------------------------------------- 
    def store_transition(self, state, action, reward, next_state, done, goal, achieved_goal):
        # Temporarily store in episode buffer for HER
        self.episode_buffer.append(
            (state, action, reward, next_state, done, achieved_goal)
        )

        # When episode ends, apply HER
        if done:
            self._store_episode()
            self.episode_buffer = []
    # --------------------------------------------------------------------------------------------------------------------------------------- 

    def _store_episode(self):
        T = len(self.episode_buffer)

        for t in range(T):
            state, action, reward, next_state, done, achieved_goal = self.episode_buffer[t]

            # store original transition
            self.buffer.append((state, action, reward, next_state, done))

            # HER relabeling (future)
            for _ in range(self.k):
                future_t = random.randint(t, T - 1)
                future_ag = self.episode_buffer[future_t][5]  # achieved_goal at future_t

                next_ag = (
                    self.episode_buffer[t + 1][5] if t + 1 < T else achieved_goal
                )

                her_reward = self.env.unwrapped.compute_reward(next_ag, future_ag, {})
                her_done = her_reward == 0

                her_state = self._replace_desired_goal(state, future_ag)
                her_next_state = self._replace_desired_goal(next_state, future_ag)

                self.buffer.append((her_state, action, her_reward, her_next_state, her_done))


# --------------------------------------------------------------------------------------------------------------------------------------- 
    def _replace_desired_goal(self, state, new_goal):
        state = state.copy()

        obs_dim = self.state_dim - 2 * self.goal_dim
        dg_start = obs_dim
        dg_end = obs_dim + self.goal_dim

        state[dg_start:dg_end] = new_goal
        return state
# --------------------------------------------------------------------------------------------------------------------------------------- 
    def sample(self):
        if len(self.buffer) < self.batch_size:
            return None

        batch = random.sample(self.buffer, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        return (
            torch.FloatTensor(states),
            torch.FloatTensor(actions),
            torch.FloatTensor(rewards).unsqueeze(1),
            torch.FloatTensor(next_states),
            torch.BoolTensor(dones).unsqueeze(1),
        )

# --------------------------------------------------------------------------------------------------------------------------------------- 

    def __len__(self):
        return len(self.buffer)
# --------------------------------------------------------------------------------------------------------------------------------------- 

#stores past experiences to enable efficient, off-policy learning by breaking time based correlations
class replayBuffer():
    # max_size = max size of the mempry to prevent unbounded problems
    # input shape= obs dim
    # n_actions = number of actions  
    def __init__(self, max_size, input_shape, n_actions): 
        self.mem_size = max_size
        self.mem_counter = 0 # keeps track of first available memory
        self.memory_of_state = np.zeros((self.mem_size, input_shape))

        self.new_state_memory = np.zeros((self.mem_size, input_shape)) # keep track of states that result after our actions taken
        self.action_memory = np.zeros((self.mem_size, n_actions))
        self.reward_memory = np.zeros(self.mem_size) # remember the rewards as the agents steps through env
        self.terminal_memory = np.zeros(self.mem_size, dtype=bool) # storeing the compleated or done "flags" from the env
# --------------------------------------------------------------------------------------------------------------------------------------- 
    def store_transition(self, state, action, reward, new_state, done): # when the model reaches the end of the run we are going to store the info from it here
        index = int(self.mem_counter % self.mem_size) # find the first avalible memory to write to in the array

        self.memory_of_state[index] = state
        self.new_state_memory[index] = new_state
        self.action_memory[index] = action
        self.reward_memory[index] = reward
        self.terminal_memory[index] = done

        self.mem_counter += 1 
# --------------------------------------------------------------------------------------------------------------------------------------
    def buffer_sample(self, batch_size):
        max_mem = min(self.mem_counter, self.mem_size) # we get the amount of memory that we have stored in the buffer

        batch = np.random.choice(max_mem, batch_size) # get a random seq of random ints between zero and the max

        # based on the array of random integers made in the batch we will sample from the memory arrays

        states = self.memory_of_state[batch]#sample the memories choosen at random
        new_states = self.new_state_memory[batch] # sample the same for the new states
        actions = self.action_memory[batch]
        rewards = self.reward_memory[batch] 
        terminal_flages = self.terminal_memory[batch]

        return states, new_states, actions, rewards, terminal_flages
    
#This should work fine as our replay buffer since it's job is to rememebr past experiences but with taking out the context of time
# ---------------------------------------------------------------------------------------------------------------------------------------

# SAC Soft Actor Critic 
# Encourages/Maximizing entropy/exploration of the enviroment in an effience manner
# In summary the model tries to "explore better"  

class CriticNetwork(nn.Module):
    #lr = learning rate
    #input dim = the dimention of the input given fromt he enviroment
    #n actions = number of actions
    #name = the name to store the model for checkpointing
    #layer1 and layer2 = defining the dim for the layers that will make up the neural network 
    #checkPoint dir = where the model will be stored 
    def __init__(self, lr, input_dim, n_actions, name='Critic', 
                 layer1_dim=256 ,layer2_dim = 256, checkPoint_dir = "SAC_2"):
        super(CriticNetwork, self).__init__()
        # saving the variables 
        self.input_dim = input_dim
        self.n_actions = n_actions
        self.name = name
        self.layer1_dim = layer1_dim
        self.layer2_dim = layer2_dim
        self.checkpoint_dir = checkPoint_dir
        self.checkpoint_file = os.path.join(self.checkpoint_dir, name + '_sac')

        # make the NN
        # here the critic is evaluating the value of a state action pair
        self.fc1 = nn.Linear(self.input_dim + n_actions, self.layer1_dim)

        self.fc2 = nn.Linear(self.layer1_dim, self.layer2_dim)
        # same as before in PPO we are outputing a scalar value
        self.out = nn.Linear(self.layer2_dim, 1)

        # set the optimizer (I did not give self .parameters nn.Module did)
        self.optimizer = optim.Adam(self.parameters(), lr=lr)
        self.device = device 
        self.relu = nn.ReLU()
        self.to(self.device)
# --------------------------------------------------------------------------------------------------------------------------------------
    def forward(self, action, state):
        action_value = self.fc1(torch.cat([state, action], dim=1)) # torch.cat makes a state action pair to feed in
        action_value = self.relu(action_value)
        action_value = self.fc2(action_value)
        action_value = self.relu(action_value)

        out = self.out(action_value)
        return out
# --------------------------------------------------------------------------------------------------------------------------------------
    def save_checkpoint(self):
        torch.save(self.state_dict(), self.checkpoint_file)
# --------------------------------------------------------------------------------------------------------------------------------------
    def load_checkpoint(self):
        self.load_state_dict(torch.load(self.checkpoint_file))





# --------------------------------------------------------------------------------------------------------------------------------------
# this is our critic network evaluated a state/set of states given 
class ValueNetwork(nn.Module):
    def __init__(self, lr, input_dims, 
                name = 'value',layer1_dims=256, layer2_dims=256, checkPoint_dir = "SAC_2"):
        super(ValueNetwork, self).__init__()

        # should look similar to the NN before just with ignoring the actions since we only care about the states
        self.input_dims = input_dims
        self.name = name
        self.layer1_dim = layer1_dims
        self.layer2_dim = layer2_dims
        self.checkpoint_dir = checkPoint_dir
        self.checkpoint_file = os.path.join(self.checkpoint_dir, name + '_SAC')


        # check this line for error later
        self.fc1 = nn.Linear(self.input_dims, self.layer1_dim)

        self.fc2 = nn.Linear(self.layer1_dim, self.layer2_dim)
        self.out = nn.Linear(self.layer2_dim, 1)
        self.optimizer = optim.Adam(self.parameters(), lr=lr)
        self.device = device 
        self.relu = nn.ReLU()
        self.to(self.device)
# --------------------------------------------------------------------------------------------------------------------------------------
    def forward(self, state):
        first = self.fc1(state)
        first = self.relu(first)
        second = self.fc2(first)
        second = self.relu(second)

        out = self.out(second)

        return out
# --------------------------------------------------------------------------------------------------------------------------------------
    def save_checkpoint(self):
        torch.save(self.state_dict(), self.checkpoint_file)
# --------------------------------------------------------------------------------------------------------------------------------------
    def load_checkpoint(self):
        self.load_state_dict(torch.load(self.checkpoint_file))
# --------------------------------------------------------------------------------------------------------------------------------------


class ActorNetwork(nn.Module):
    # key:
    # max action = same as PPO the model with be using tanh to contrain the output of the NN
    # but if the enviroment has a bound that is greater then max action will multiply against it to scale
    def __init__(self, lr, input_dims, max_action,
                layer1_dim=256, layer2_dim=256, n_actions = 2, name = "actor", checkpoint_dir = "SAC_2"):
            super(ActorNetwork, self).__init__()
            self.input_dims = input_dims
            self.max_action = max_action
            self.layer1_dim = layer1_dim
            self.layer2_dim = layer2_dim
            self.n_action = n_actions
            self.name = name
            self.checkpoint_dir = checkpoint_dir
            self.checkpoint_file = os.path.join(self.checkpoint_dir, name + '_SAC')
            
            # new variable
            # since the model is working logs we need some noise to prevent us from putting 0 in the log since log(0) = undefined
            self.reparam_noise = 1e-6

            self.fc1 = nn.Linear(self.input_dims, self.layer1_dim)
            self.fc2 = nn.Linear(self.layer1_dim, self.layer2_dim)

            self.mean = nn.Linear(self.layer2_dim, self.n_action)
            self.std_div = nn.Linear(self.layer2_dim, self.n_action)

            self.optimizer = optim.Adam(self.parameters(), lr=lr)
            self.device = device 
            self.relu = nn.ReLU()
            self.to(self.device)
# --------------------------------------------------------------------------------------------------------------------------------------
    def forward(self, state):

        feedIn = self.fc1(state)
        feedInReLu = self.relu(feedIn)
        feedIn2 = self.fc2(feedInReLu)
        feedIn2ReLu = self.relu(feedIn2)

        mean_prob = self.mean(feedIn2ReLu)

        log_std = self.std_div(feedIn2ReLu)
        # prevents distribution from being to wide (we can't let 0 be the min)
        # this is used in clamping the log function since it is fed into the logs
        #source: https://ai.stackexchange.com/questions/40285/why-clamp-std-for-reparameterization-trick-between-20-and-2
        log_std = torch.clamp(log_std, -20, 2)

        # log_std = torch.clamp(log_std, -20, 2)
        std = log_std.exp()


        # note in this case since we are looking between 0 and 1 sigmoid works here 2 its just more expensive
        # this is also valid: std_div = nn.Sigmoid(std_div)

        return mean_prob, std
# --------------------------------------------------------------------------------------------------------------------------------------

    def sample_normal(self, state, reparam = True):
        mean, std_div = self.forward(state)
        
        probabilites = Normal(mean, std_div) # fun act: "bell curve", "gaussian distribution", and "normal distribution" are refer to the same thing

        if reparam:# rsample will be called for evaluating the actor since we need to do backpropagation on it
            actions = probabilites.rsample()
        else:
            actions = probabilites.sample() # but for eval on with the critics we don't want to

        squashed = torch.tanh(actions) # error caught by commentor in vid bc it allows for negative value to be in the log

        max_action = torch.tensor(self.max_action, dtype=torch.float).to(self.device)

        action_taken = squashed * max_action 

        # not used for generating new action but is used for calcing the loss function of NN
        log_probs = probabilites.log_prob(actions) # reason why we avoid 0

        # same formula used from the proof in the PPO we unqueze the tanh not the regular
        log_probs -= torch.log(1-squashed.pow(2) + self.reparam_noise)
        # loss would like a scalar quantity
        log_probs = log_probs.sum(1, keepdim=True)

        return action_taken, log_probs
# --------------------------------------------------------------------------------------------------------------------------------------
    def save_checkpoint(self):
        torch.save(self.state_dict(), self.checkpoint_file)
# --------------------------------------------------------------------------------------------------------------------------------------
    def load_checkpoint(self):
        self.load_state_dict(torch.load(self.checkpoint_file))
# --------------------------------------------------------------------------------------------------------------------------------------

# building the agent 

class SACAgent():
    #reward scale = affects Q-value magnitude
    #gamma = discount factor (range (0 - 1)) desides of the model is more focused on more short term reward if low and vice versa (in our case we are future focused)
    #tau = soft update coefficient (Polyak coefficient = 1-tau) used to slowly update the parameters of the target Q-networks rather then fully send over the weights due to stability.
    def __init__(self, lrActor = 0.0003, lrCritic=0.0003, input_dims = 8, env = None, tau = 0.005, batch_size = 256,
                gamma = 0.99, n_actions = 2, max_size=100000, layer1_dim = 256, layer2_dim = 256, reward_scale = 2):
            #input_dims = obs_dim + goal_dim

            self.gamma = gamma
            self.tau = tau
            self.memory = HindsightExperienceReplay(input_dims, n_actions, max_size, batch_size,env)
            self.batch_size = batch_size
            self.n_actions = n_actions
            # setting up the NN's 
            self.actor = ActorNetwork(lr = lrActor, input_dims=input_dims, n_actions=n_actions,
                                      name = "actor", max_action=env.action_space.high)
            
            # same network taking in the same data but we will take the min of the results to put in to the loss function
            # aka reduce overestimation bais by havig twin critics for both the value and critic nets

            self.critic_1 = CriticNetwork(lr = lrCritic, input_dim=input_dims, n_actions=n_actions, name = "critic_1")
            self.critic_2 = CriticNetwork(lr = lrCritic, input_dim=input_dims, n_actions=n_actions, name = "critic_2")

            self.value = ValueNetwork(lr = lrCritic, input_dims=input_dims, name = "value")
            self.target = ValueNetwork(lr = lrCritic, input_dims=input_dims, name = "target")

            self.scale = reward_scale
            # sets the starting values in the target value network to the values of the target network before both go their seperate ways
            self.update_net_params(tau=1)
            self.mse = nn.MSELoss()
            self.alpha = 0.2
# --------------------------------------------------------------------------------------------------------------------------------------

    def choose_action(self, observation):
        state = torch.tensor([observation], dtype = torch.float).to(self.actor.device)
        with torch.no_grad():
            actions, _ = self.actor.sample_normal(state, reparam=False)

        return actions.detach().cpu().numpy()[0]
    
# --------------------------------------------------------------------------------------------------------------------------------------
    def remember(self, state, action, reward, new_state, done, goal, achieved_goal):
        self.memory.store_transition(
            state, action, reward, new_state, done, goal, achieved_goal
        )
# --------------------------------------------------------------------------------------------------------------------------------------
    # update the target value from the from the value state nn
    def update_net_params(self, tau = None):
        # at the start we want the tau to be 1 since it starts as copy but will detach over time
        if tau is None:
            tau = self.tau
        
        target_val_params = self.target.named_parameters()
        value_params = self.value.named_parameters()

        target_val_state_dict = dict(target_val_params)
        value_state_dict = dict(value_params)

        for name in target_val_state_dict:
            target_val_state_dict[name] = (
                tau * value_state_dict[name].clone()
                + (1 - tau) * target_val_state_dict[name].clone()
            )

        self.target.load_state_dict(target_val_state_dict)
# --------------------------------------------------------------------------------------------------------------------------------------
    def save_models(self):
        print("..........Saving everything pray this works..........")
        self.actor.save_checkpoint()
        self.value.save_checkpoint()
        self.target.save_checkpoint()
        self.critic_1.save_checkpoint()
        self.critic_2.save_checkpoint()

# --------------------------------------------------------------------------------------------------------------------------------------
    def load_models(self):
        print("..........Loading everything pray this works..........")
        self.actor.load_checkpoint()
        self.value.load_checkpoint()
        self.target.load_checkpoint()
        self.critic_1.load_checkpoint()
        self.critic_2.load_checkpoint()
# --------------------------------------------------------------------------------------------------------------------------------------

# --------------------------------------------------------------------------------------------------------------------------------------
    def learn(self):
        # check if the memory has at least enough data to learn from aka the batch
        # if self.memory. < self.batch_size:
        #     return
        
        # if the batch is filled then we start learning
        sampled_transitions = self.memory.sample()
        if sampled_transitions is not None:
            state, action, reward, new_state, done = sampled_transitions
        else:
            return

        # turn the numpy arrays into torch
        # state = torch.tensor(state, dtype=torch.float).to(self.actor.device)
        # action = torch.tensor(action, dtype=torch.float).to(self.actor.device)
        # reward = torch.tensor(reward, dtype=torch.float).to(self.actor.device)
        # new_state = torch.tensor(new_state, dtype=torch.float).to(self.actor.device)
        # done = torch.tensor(done, dtype=torch.bool).to(self.actor.device)
        # goal = torch.tensor(goal, dtype=torch.float).to(self.actor.device)


        #NN time batch dim is .view(-1)

        value = self.value(state).view(-1) # collapse along the batch dim (remove unnessisary dim)
        new_value = self.target(new_state).view(-1)
        done = done.view(-1)
        new_value[done] = 0.0

        actions, log_probs = self.actor.sample_normal(state, reparam=False)
        log_probs = log_probs.view(-1)

        q1_new_policy = self.critic_1.forward(actions, state)
        q2_new_policy = self.critic_2.forward(actions, state)
        # mentioned having the min of the two helps prevent overestimation bias and improves the stabiolity of learning
        # source: https://www.geeksforgeeks.org/deep-learning/soft-actor-critic-reinforcement-learning-algorithm/
        critic_value = torch.min(q1_new_policy, q2_new_policy)

        critic_value = critic_value.view(-1)

        self.value.optimizer.zero_grad() # video made an error 

        value_target = (critic_value - self.alpha * log_probs).detach()

        # reason 0.5 is a math trick to simplify calcing the gradient
        # mean squared error = (Q_pred - Q_target)^2
        # so basically if we calc with respect to Q_pred - Q_target = x it is x^2
        # derivative of x^2 = 2x in backpropagation 
        # 2x * 0.5 = x <- x what we care about
        # source: https://datascience.stackexchange.com/questions/53171/why-does-putting-a-1-2-in-front-of-the-squared-error-make-the-math-easier#:~:text=1%20Answer&text=A%20major%20reason%20for%20using,value(s)%20of%20x.
        value_loss = 0.5 * self.mse(value, value_target)
        # every time in back propagation a value graph is created then deleted unless this is set to true to save it 
        value_loss.backward()
        self.value.optimizer.step()

        # actor network 
        actions, log_probs = self.actor.sample_normal(state, reparam=True)
        log_probs = log_probs.view(-1)
        # copied from the critic part
        # everything is almost the same only dif is the values came from rsample()
        q1_new_policy = self.critic_1.forward(actions, state)
        q2_new_policy = self.critic_2.forward(actions, state)

        critic_value = torch.min(q1_new_policy, q2_new_policy)
        critic_value = critic_value.view(-1)
        # check if unstable here
        actor_loss = self.alpha * log_probs - critic_value
        actor_loss = actor_loss.mean()
        self.actor.optimizer.zero_grad()
        actor_loss.backward()
        self.actor.optimizer.step()

        self.critic_1.optimizer.zero_grad()
        self.critic_2.optimizer.zero_grad()
        #q_hat = the target q value used to train the critic networks
        # math in english: immediate reward  + the discount value of the next state with entropy included
        with torch.no_grad():
            next_action, next_log_prob = self.actor.sample_normal(new_state, reparam=False)

            # make sure all shapes are [batch_size, 1]
            reward = reward.view(-1, 1)
            new_value = new_value.view(-1, 1)
            next_log_prob = next_log_prob.view(-1, 1)

            q_hat = self.scale * reward + self.gamma * (new_value - self.alpha * next_log_prob)

        # Critic predictions (keep shape [batch_size,1])
        q1_old_policy = self.critic_1.forward(action, state)
        q2_old_policy = self.critic_2.forward(action, state)

        critic_1_loss = 0.5 * self.mse(q1_old_policy, q_hat)
        critic_2_loss = 0.5 * self.mse(q2_old_policy, q_hat)

        critic_loss = critic_1_loss + critic_2_loss
        critic_loss.backward()
        self.critic_1.optimizer.step()
        self.critic_2.optimizer.step()

        self.update_net_params()

# 
# --------------------------------------------------------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------------------------------------------------------



















