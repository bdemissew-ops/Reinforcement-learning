import torch
import torch.nn as nn
from torch.distributions import Normal
import numpy as np
import torch.optim as optim
from pathlib import Path
import os


#back up version on computing with newer version where my alpha will be calculated automatically rather then a constant
# match up with the newer versions of SAC: 
# reference: https://arxiv.org/pdf/1801.01290

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# rip to what ever pc has to run this
# update: mine

# since I was learn from an old reference my code is out of data so I will need to debug it to fix it

# amount of times failed to run: 32




# reference: https://www.youtube.com/watch?v=ioidsRlf79o - great vid 
# https://www.geeksforgeeks.org/machine-learning/on-policy-vs-off-policy-methods-reinforcement-learning/

# SAC is an off policy: "Learn from a different strategy (potentially better or more informed) than what you're currently using."
# aka the model is not learning from what it is currently doing but rather a stratagy based on past experiences or even hypothetical events
# I like this phrase best: "Now, Suppose you're watching videos of people riding bikes and learning from their experiences, not just your own. In RL, off-policy methods allow the algorithm to learn from a different policy than the one it is currently using. This means the algorithm can learn from past experiences or even from hypothetical situations. This approach is often more flexible and efficient."
# Basically off policy due to trying to learn off a another done stratagy allows for faster but also flexable learning with the weakness of high varience comparied to on policy methods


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
        index = self.mem_counter % self.mem_size # find the first avalible memory to write to in the array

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
                 layer1_dim=256 ,layer2_dim = 256, checkPoint_dir = "learning RL\SAC"):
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
                name = 'value',layer1_dims=256, layer2_dims=256, checkPoint_dir = "learning RL\SAC"):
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
                layer1_dim=256, layer2_dim=256, n_actions = 2, name = "actor", checkpoint_dir = "learning RL\SAC"):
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

        std_div = self.std_div(feedIn2ReLu)
        # prevents distribution from being to wide (we can't let 0 be the min)
        # this is used in clamping the log function since it is fed into the logs
        std_div = torch.clamp(std_div, min=self.reparam_noise, max=1)

        # log_std = torch.clamp(log_std, -20, 2)
        # std = log_std.exp()


        # note in this case since we are looking between 0 and 1 sigmoid works here 2 its just more expensive
        # this is also valid: std_div = nn.Sigmoid(std_div)

        return mean_prob, std_div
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

            self.gamma = gamma
            self.tau = tau
            self.memory = replayBuffer(max_size, input_dims, n_actions)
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

            # alpha is now a learned param so we are now making sure the model cares about it
            self.target_entropy = -n_actions # the most common defualt I could find
            self.log_alpha = torch.tensor([0.0], requires_grad=True, device=self.actor.device)
            self.alpha_optimizer = optim.Adam([self.log_alpha], lr=lrActor)

            self.scale = reward_scale
            # sets the starting values in the target value network to the values of the target network before both go their seperate ways
            self.update_net_params(tau=1)
            self.mse = nn.MSELoss()


            # adding a delay to the policy so I lag behind
            self.learn_step_counter = 0
            self.policy_delay = 2  # update policy every 2 critic updates


# --------------------------------------------------------------------------------------------------------------------------------------

    def choose_action(self, observation):


        state = torch.tensor([observation], dtype = torch.float).to(self.actor.device)
        with torch.no_grad():
            actions, _ = self.actor.sample_normal(state, reparam=False)

        return actions.detach().cpu().numpy()[0]
    
# --------------------------------------------------------------------------------------------------------------------------------------
    def remember(self, state, action, reward, new_state, done):
        self.memory.store_transition(state, action, reward, new_state, done)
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

        for name in value_state_dict:
            value_state_dict[name] = tau * value_state_dict[name].clone() + (1-tau)*target_val_state_dict[name].clone()

        self.target.load_state_dict(value_state_dict)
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
        # counter gets updated
        self.learn_step_counter += 1


        # check if the memory has at least enough data to learn from aka the batch
        if self.memory.mem_counter < self.batch_size:
            return
        
        
        # if the batch is filled then we start learning
        state, new_state, action, reward, done = self.memory.buffer_sample(self.batch_size)

        # turn the numpy arrays into torch
        state = torch.tensor(state, dtype=torch.float).to(self.actor.device)
        action = torch.tensor(action, dtype=torch.float).to(self.actor.device)
        reward = torch.tensor(reward, dtype=torch.float).to(self.actor.device)
        new_state = torch.tensor(new_state, dtype=torch.float).to(self.actor.device)
        done = torch.tensor(done, dtype=torch.bool).to(self.actor.device)
        



        # critic update time

        #q_hat = the target q value used to train the critic networks
        # math in english: immediate reward  + the discount value of the next state with entropy included
        # q_hat = self.scale * reward + self.gamma * new_value

        next_actions, next_log_probs = self.actor.sample_normal(new_state, reparam=False)
        next_log_probs = next_log_probs.view(-1)
        q1_target_next = self.critic_1.forward(next_actions, new_state).view(-1)
        q2_target_next = self.critic_2.forward(next_actions, new_state).view(-1)
        q_target_min = torch.min(q1_target_next, q2_target_next)
        alpha = self.log_alpha.exp()

        q_hat = reward + self.gamma * (1 - done.float()) * (q_target_min - alpha * next_log_probs)


        q1_old_policy = self.critic_1.forward(action, state).view(-1)
        q2_old_policy = self.critic_2.forward(action, state).view(-1)
        critic_1_loss = 0.5 * self.mse(q1_old_policy ,q_hat)
        critic_2_loss = 0.5 * self.mse(q2_old_policy ,q_hat)

        self.critic_1.optimizer.zero_grad()
        self.critic_2.optimizer.zero_grad()

        
        critic_loss = critic_1_loss + critic_2_loss
        critic_loss.backward()
        self.critic_1.optimizer.step()
        self.critic_2.optimizer.step()

        # delayed actor/policy part

        if self.learn_step_counter % self.policy_delay == 0:
            actions, log_probs = self.actor.sample_normal(state, reparam=False)
            log_probs = log_probs.view(-1)

            # compute current alpha
            alpha = self.log_alpha.exp()

            # update log_alpha to minimize divergence from target entropy
            # math in english: learnable param * (log probability of the actions sampled + desired entropy level)
            alpha_loss = -(self.log_alpha * (log_probs + self.target_entropy).detach()).mean()

            # backprop alpha
            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step()

            #actors turn

            q1_new_policy = self.critic_1.forward(actions, state)
            q2_new_policy = self.critic_2.forward(actions, state)
            # mentioned having the min of the two helps prevent overestimation bias and improves the stabiolity of learning
            # source: https://www.geeksforgeeks.org/deep-learning/soft-actor-critic-reinforcement-learning-algorithm/
            critic_value = torch.min(q1_new_policy, q2_new_policy)

            critic_value = critic_value.view(-1)

            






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
            actor_loss = alpha * log_probs - critic_value
            actor_loss = actor_loss.mean()
            self.actor.optimizer.zero_grad()
            actor_loss.backward()
            self.actor.optimizer.step()




        self.update_net_params()

#vid: 45:54
# --------------------------------------------------------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------------------------------------------------------



















