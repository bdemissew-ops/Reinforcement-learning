import os
import pprint
import torch
import torch.nn as nn
from torch.distributions import Normal # for continous action spaces
from torch.distributions import Categorical # for descrete action spaces
import numpy as np
import torch.optim as optim
from pathlib import Path


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#welcome to my attempt to learn PPO via coding from scratrch seperatly and then trying to make it do gymnasium
#https://www.youtube.com/watch?v=hlv79rcHws0&t=586s and as a referece

class PPO_Mem:
    def __init__(self, batch_size): # yes I tried to make it in the format of a slope
        self.batch_size = batch_size
        self.actions = []
        self.rewards = []
        self.states = []
        self.probs = []
        self.dones = []
        self.vals = []
        
#---------------------------------------------------------------------------------------------------------------------------------------------------------------
    def gen_batches(self):
        n_states = len(self.states)
        if n_states == 0:
            return None  # or raise an informative error

        # Convert states, actions, probs to torch tensors
        actions = torch.as_tensor(torch.cat([a.unsqueeze(0) if torch.is_tensor(a) else torch.tensor(a, dtype=torch.float32).unsqueeze(0) for a in self.actions], dim=0), device=device, dtype=torch.float32)
        states  = torch.as_tensor(torch.cat([s.unsqueeze(0) if torch.is_tensor(s) else torch.tensor(s, dtype=torch.float32).unsqueeze(0) for s in self.states], dim=0), device=device, dtype=torch.float32)
        probs   = torch.as_tensor(torch.cat([p.unsqueeze(0) if torch.is_tensor(p) else torch.tensor(p, dtype=torch.float32).unsqueeze(0) for p in self.probs], dim=0), device=device, dtype=torch.float32)


        # states = torch.tensor(np.array(self.states, dtype=np.float32), device=device)
        # actions = torch.tensor(np.array(self.actions, dtype=np.float32), device=device)
        # probs = torch.tensor(np.array(self.probs, dtype=np.float32), device=device)

        # Keep rewards, vals, dones as Python lists for GAE
        rewards_list = self.rewards.copy()
        vals_list = self.vals.copy()
        dones_list = self.dones.copy()

        # Create shuffled batch indices
        indices = np.arange(n_states, dtype=np.int64)
        np.random.shuffle(indices)
        batch_start = np.arange(0, n_states, self.batch_size)
        batches = [indices[i:i + self.batch_size] for i in batch_start]

        return states, actions, probs, vals_list, rewards_list, dones_list, batches

        
#---------------------------------------------------------------------------------------------------------------------------------------------------------------
    def store_mem(self, state, action, probs, val, reward, done_flag):
        self.states.append(state)
        self.probs.append(probs)
        self.actions.append(action)
        self.vals.append(val)
        self.rewards.append(reward)
        self.dones.append(done_flag)
#---------------------------------------------------------------------------------------------------------------------------------------------------------------
    def clear_mem(self):
        self.actions = []
        self.rewards = []
        self.states = []
        self.probs = []
        self.dones = []
        self.vals = []
#---------------------------------------------------------------------------------------------------------------------------------------------------------------





# PPO is a actor-critic model 

class Actor(nn.Module):

    def __init__(self, obs_dim, action_dim, lr, 
                 checkpoint_file="learning RL", file_name="PPO_actor", checkpoint_dir = "PPO"):
        super().__init__()
        self.checkpoint_file = checkpoint_file
        self.file_name = file_name
        # nn.Sequential makes the forward pass easier 
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, action_dim),
            # if the action space is descrete then end with softmax
        )
        #
        
        # One log_std per action dimension (learned)
        self.log_std = nn.Parameter(torch.zeros(action_dim))

        self.opt = optim.Adam(self.parameters(), lr=lr)

        
        #PPO is not just learning what actions work it also learns which actions should become more likely in the future
        # it does this through log-probability

        self.checkpoint_file = os.path.join(checkpoint_dir, file_name)

        self.to(device)
# --------------------------------------------------------------------------------------------------------------------------------------
    def forward(self, state):
        mean = self.net(state) # feed state tensor through the net

        # # prevents distribution from being to wide (we can't let 0 be the min)
        # # this is used in clamping the log function since it is fed into the logs
        # #source: https://ai.stackexchange.com/questions/40285/why-clamp-std-for-reparameterization-trick-between-20-and-2
        
        log_std = torch.clamp(self.log_std, -20, 2)
        std = torch.exp(log_std)

        # Creates a Gaussian distribution object from PyTorch
        # math notation for Nerds: π(a∣s)=N(μ(s),σ^2)
        dist = Normal(mean, std)
        raw_action = dist.rsample()
        action = torch.tanh(raw_action)

        # Sum over action dimensions
        eps = 1e-6
        # log_prob correction for Tanh
        log_prob = dist.log_prob(raw_action).sum(dim=-1)
        log_prob -= torch.sum(torch.log(1 - action.pow(2) + eps), dim=-1)

        return action, log_prob
# --------------------------------------------------------------------------------------------------------------------------------------
    def evaluate_actions(self, state, action):

        mean = self.net(state)
        

        log_std = torch.clamp(self.log_std, -20, 2)
        std = torch.exp(log_std)

        dist = Normal(mean, std)
        #MATH
        eps = 1e-6
        safe_action = action.clamp(-1 + eps, 1 - eps)
        raw_action = torch.atanh(safe_action)

        log_prob = dist.log_prob(raw_action).sum(dim=-1)
        log_prob -= torch.sum(torch.log(1 - safe_action.pow(2) + eps), dim=-1)

        entropy = dist.entropy().sum(dim=-1)

        return log_prob, entropy
# --------------------------------------------------------------------------------------------------------------------------------------
    def save_checkpoint(self):
        torch.save(self.state_dict(), self.checkpoint_file)
# --------------------------------------------------------------------------------------------------------------------------------------
    def load_checkpoint(self):
        self.load_state_dict(torch.load(self.checkpoint_file))
# --------------------------------------------------------------------------------------------------------------------------------------

# The critic is almost the same as the actor
# What they share: input State, MLP structure
# Different: Actor gives: Distribution parameters, Critic gives: Single number
# Loss actor: PPO clipped objective; critic Loss: Regression (MSE)
# Stochastic/randomness: actor == yes, critic == no

# based on this the critic was not made from the depths of math hell
# aka i like the critic
class Critic(nn.Module):
    def __init__(self, obs_dim, lr, 
                file_name="PPO_critic", checkpoint_dir = "PPO"):
        super().__init__()
        # copied code from actor
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )

        self.opt = optim.Adam(self.parameters(), lr=lr)
        self.checkpoint_file = os.path.join(checkpoint_dir, file_name)

        self.to(device)
# --------------------------------------------------------------------------------------------------------------------------------------
    def forward(self, state):
        value = self.net(state)
        # make a tensor into a normal scalar number
        return value
# --------------------------------------------------------------------------------------------------------------------------------------
    def save_checkpoint(self):
        torch.save(self.state_dict(), self.checkpoint_file)
# --------------------------------------------------------------------------------------------------------------------------------------
    def load_checkpoint(self):
        self.load_state_dict(torch.load(self.checkpoint_file))
# --------------------------------------------------------------------------------------------------------------------------------------


# this is what the actor and critic outputs mean: 
# actor: What should I do using complex math?
# critic: I'm going to rate this state we are at using a number.



#now combine them: I have no idea what I am doing prey this works

# PPO is a on policy model so it tries to improve itself to approximate the policy fonction directly 
# aka "On-policy methods are about learning from what you are currently doing" - https://www.geeksforgeeks.org/machine-learning/on-policy-vs-off-policy-methods-reinforcement-learning/
class ActorCritic(nn.Module):
    def __init__(self, action_dim,state_dim):
        super().__init__()

        self.structure = nn.Sequential(
                    nn.Linear(state_dim, 256),
                    nn.ReLU(),
                    nn.Linear(256, 256),
                    nn.ReLU(),
                    nn.Linear(256, 256),
                    nn.ReLU()
                )
        self.actor_mean = nn.Linear(256, action_dim)
        self.actor_log_std = nn.Linear(256, action_dim)


        self.critic = nn.Sequential(nn.Linear(256, 1),)
    
    
    
    
    def _features(self, state):
        return self.structure(state)
    
    
    
    #output(policy (surrogate) loss, value function loss, entropy bonus)
    # why it works: MATH TO MUCH MATH
    def evaluate(self, states, actions):#is used later when PPO is re-evaluating those same actions during training
        features = self._features(states)
        
        #Actor outputs: mean and standard deviation 
        mean = self.actor_mean(features)
        log_std = self.actor_log_std(features).clamp(-20, 2)
        std = torch.exp(log_std)
        # Gaussian distribution part (yes it is called only normal I like "bell curve" more)
        dist = Normal(mean, std)
        
        # Invert tanh bc we need the true actions here
        eps = 1e-6
        raw_actions = torch.atanh(actions.clamp(-1 + eps, 1 - eps))


        # correction of the log via the most painfull math I have ever seen
        # summary: reason is tanh compresses everything in the [-1,1] range but if a finction compresses a space then the density rises
        # how? 
        # key: Normal distribution → u → tanh(u) → action a
        # u = tanh^-1(a) and a = tanh(u)
        # derivative gives us how much space was compressed
        # d/du tanh(u) = 1 - tanh^2(u) -> da/du = 1 - a^2
        # this says How much a small change in u changes a high val = lots of compression; low val = small
        # if density is 1/(1 - a^2) then the stretch is 1 - a^2
        # log probabilites (mostly for numaric stability) 

        log_prob = dist.log_prob(raw_actions).sum(-1)
        # so log(1/(1-a^2)) = - log(1 - a^2)
        log_prob -= torch.sum(
            torch.log(1 - actions.pow(2) + eps), dim=-1 #looks familiar?
        # summary: calculus baby I can't escape it
        )

        entropy = dist.entropy().sum(-1)#used as an exploration bonus (free function no extra code)
        value = self.critic(features).squeeze(-1)

        return value, log_prob, entropy
    

    def act(self, state):# is used when the policy is interacting with the environment
        features = self._features(state)
        mean = self.actor_mean(features)
        log_std = self.actor_log_std(features).clamp(-20, 2)

        std = torch.exp(log_std)

        dist = Normal(mean, std)
        #There are 2 versions of the sample() to note
        #sample() = gives back a normal sample as if pulled from the NN with torch.no_grad() on so no backpropagation since the computation graph cant grow
        #rsample() = gives back a sample and some noise (reparameterization trick) is used to keep the graph alive 
        # source I found info pretty neat: https://stackoverflow.com/questions/60533150/what-is-the-difference-between-sample-and-rsample
        raw_action = dist.rsample()
        #squishing the action to enforce bounds
        action = torch.tanh(raw_action)

        # I am not writing that again
        log_prob = dist.log_prob(raw_action).sum(-1)
        log_prob -= torch.sum(
            torch.log(1 - action.pow(2) + 1e-6), dim=-1
        )

        value = self.critic(features).squeeze(-1)


        # math is similar but the outcome is not the action returned is what we use in the eviroment
        # there is no eval of a action passed in just stuff with a new one
        return action, log_prob, value


    # returns the critc value for a state
    def forward(self, state):
        features = self._features(state)
        value = self.critic(features).squeeze(-1)
        return value




    # for training using gae (everything is assumed at time t)
    def compute_gae(self, rewards, values, dones, gamma=0.99, lam=0.95, last_value=0):
        advantages = []
        gae = 0
        # Append last value for bootstrapping
        values = values + [last_value]

        for step in reversed(range(len(rewards))):
            delta = rewards[step] + gamma * values[step + 1] * (1 - dones[step]) - values[step]
            #formula = r + gamma * v(s_(t + 1)) - v(s_t)
            # positive value = outcome is better thene expectied and vice versa 
            
            gae = delta + gamma * lam * (1 - dones[step]) * gae
            # with we are moving backwards in this for loop every new gae depends on the previous on
            # sort of variable recursion logic (forward had way to many index out of bounds)

            advantages.insert(0, gae)

        return advantages

    
# next is training for FetchPickAndPlace
    def trainFetchPickAndPlace(self,model, env, lr, gamma, gae_lambda, clip_eps, update_epochs, timesteps_per_update,updates):
        # Calculate the total state dimension for some reason it saved as a dict
        model.train()
        
        optimizer = optim.Adam(model.parameters(), lr=lr)

        
        for update in range(updates):

            states = []
            actions = []
            log_probs = []
            rewards = []
            dones = []
            values = []

            state, _ = env.reset()


            for _ in range(timesteps_per_update):
                # the state from the env is a dictionary of vectors so flatten them
                state = np.concatenate([
                    state['observation'],
                    state['achieved_goal'],
                    state['desired_goal']
                ])

                state_tensor = torch.tensor(state, dtype=torch.float32).to(device)
                

                # generate the next action to be taken and log prob of it and value
                action_tensor, log_prob_tensor, value_tensor = model.act(state_tensor)
                action_np = action_tensor.detach().cpu().numpy()
                log_prob = log_prob_tensor.item()
                value = value_tensor.item()

                # apply action
                next_state, reward, terminated, truncated, _ = env.step(action_np)
                done = terminated or truncated # if episode has ended

                # store the models experiences 
                states.append(state) #states model has been to
                actions.append(action_np)# actions taken
                log_probs.append(log_prob)# log probs of actions     
                rewards.append(reward)# rewards of actions
                dones.append(done)# if the episode ended
                values.append(value)# the value of the state           

                state = next_state

                if done:
                    state, _ = env.reset()
# end of inner for loop----------------------------------------------------
            state_tensor = torch.tensor(
                np.concatenate([
                    state['observation'],
                    state['achieved_goal'],
                    state['desired_goal']
                ]),
                dtype=torch.float32,
                device=device
            )
            # we need the most recent value from the critic for bootstrapping (no training allowed)
            with torch.no_grad():
                last_value = model.forward(state_tensor).item() if not done else 0.0            


            # Compute returns and advantages
            advantages = self.compute_gae(rewards, values, dones, gamma, gae_lambda, last_value)
            returns = np.array(advantages) + np.array(values)

            # Convert to tensors (advange gets normalized)
            states = torch.tensor(np.array(states), dtype=torch.float32).to(device)
            actions = torch.tensor(np.array(actions), dtype=torch.float32).to(device)
            log_probs_old = torch.tensor(np.array(log_probs), dtype=torch.float32).to(device)
            returns = torch.tensor(np.array(returns), dtype=torch.float32).to(device)
            advantages = torch.tensor(np.array(advantages), dtype=torch.float32).to(device)

            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

            # updating the PPO model from what was learned from interaction with the env
            for _ in range(update_epochs):
                #Evaluate all batch actions under current policy (log-prob, value, entropy)
                values_new, log_probs_new, entropy = model.evaluate(states, actions)
                # log subtraction -> ration of values inside 
                ratios = torch.exp(log_probs_new - log_probs_old)# torch.exp() also takes out the potental negative values
                #tells us how much the probability of each action changed under the new policy.
                
                #unclipped ratio
                surr1 = ratios * advantages
                #clipping ratio
                surr2 = torch.clamp(ratios, 1 - clip_eps, 1 + clip_eps) * advantages
                actor_loss = -torch.min(surr1, surr2).mean() # fun fact the negative is to Min loss 

                critic_loss = nn.MSELoss()(values_new, returns)

                entropy_loss = -entropy.mean()  # optional: weight by 0.01 in total loss

                loss = actor_loss + 0.5 * critic_loss + 0.01 * entropy_loss

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            print(f"Update {update} | Loss: {loss.item():.3f}")



        
        env.close()
        return model


# save the model
    def save_model(self, model, save_path, extra=None):

        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            "model_state_dict": model.state_dict(),
        }

        if extra is not None:
            checkpoint["extra"] = extra

        torch.save(checkpoint, save_path)

# load the model
    def load_model(self, model, load_path, device="cpu"):
        checkpoint = torch.load(load_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        
        return checkpoint.get("extra", None)

    
# test the model
    def run_test_episode(self, env, model, max_steps=1000):
        state, _ = env.reset()
        total_reward = 0.0
        step_count = 0
        infos = []
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.eval()

        with torch.no_grad():
            for _ in range(max_steps):
                state = np.concatenate([
                    state['observation'],
                    state['achieved_goal'],
                    state['desired_goal']
                ])
                state_tensor = torch.tensor(state, dtype=torch.float32, device=device)

                features = model.structure(state_tensor)
                mean_action = model.actor_mean(features)

                action = mean_action.cpu().numpy()
                action = np.clip(
                    action,
                    env.action_space.low,
                    env.action_space.high
                )

                state, reward, terminated, truncated, info = env.step(action)

                total_reward += reward
                step_count += 1
                infos.append(info)

                if terminated or truncated:
                    break

        return {
            "total_reward": total_reward,
            "episode_length": step_count,
            "terminated": terminated,
            "truncated": truncated,
            "infos": infos,
        }


# Below is a more tradition method for implementing PPO that includes the already made class of actor and critic from above

class normal_PPO_continious:
    def __init__(self, n_actions, obs_dim, gae_lambda = 0.95,
                 gamma=0.99, lr=3e-4, policy_clip=0.2, batch_size=512, n_epochs=10):
        self.gamma = gamma
        self.policy_clip = policy_clip
        self.n_epochs = n_epochs
        self.gae_lambda = gae_lambda

        self.actor = Actor(obs_dim, n_actions, lr)
        self.critic = Critic(obs_dim, lr)

        self.mem = PPO_Mem(batch_size)

        self.mse = nn.MSELoss()
#---------------------------------------------------------------------------------------------------------------------------
    def remember(self, state, action, probs, vals, reward, done_flag):
        self.mem.store_mem(state, action, probs, vals, reward, done_flag)
#---------------------------------------------------------------------------------------------------------------------------
    def save_models(self):
        print(".............SAVING pray this works.............")
        self.actor.save_checkpoint()
        self.critic.save_checkpoint()
#---------------------------------------------------------------------------------------------------------------------------
    def load_models(self):
        print(".............LOADING pray this works.............")
        self.actor.load_checkpoint()
        self.critic.load_checkpoint()
#---------------------------------------------------------------------------------------------------------------------------
    def choose_action(self, obs):
        state = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)

        with torch.no_grad():
            action, log_probs = self.actor(state)
            value = self.critic(state).item()
            

        # Remove batch dimension
        action = action.squeeze(0)
        log_prob = float(log_probs.squeeze(0).cpu().item()) 




        return action, log_prob, value
        # for training using gae (everything is assumed at time t)
#-------------------------------------------------------------------------------------------------------------
    #helps us answer the question: How much better was this action than expected?
    def compute_gae(self, rewards, values, dones, gamma=0.99, lam=0.95, last_value=0):
        # print(type(rewards))
        # print(type(values))
        # print(type(dones))
        # all are lists as intended
        
        rewards = np.array(rewards, dtype=np.float32)
        values = np.array(values + [last_value], dtype=np.float32)
        dones = np.array(dones, dtype=np.float32)
        
        
        advantages = np.zeros_like(rewards, dtype=np.float32)
        gae = 0


        for step in reversed(range(len(rewards))):
            delta = rewards[step] + gamma * values[step + 1] * (1 - dones[step]) - values[step]
            # formula = r + gamma * v(s_(t + 1)) - v(s_t)
            # positive value = outcome is better thene expectied and vice versa 
            
            gae = delta + gamma * lam * (1 - dones[step]) * gae
            # with we are moving backwards in this for loop every new gae depends on the previous on
            # sort of variable recursion logic (forward had way to many index out of bounds)

            advantages[step] = gae
        
        returns = advantages + values[:-1]
        advantages = torch.tensor(advantages, dtype=torch.float32).to(device)
        # advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        returns = torch.tensor(returns, dtype=torch.float32).to(device)
        returns = returns.detach()
        return advantages, returns


#-------------------------------------------------------------------------------------------------------------



    def learn(self):
        sampled_mem = self.mem.gen_batches()
        if sampled_mem is None:
            return
        states, actions, old_probs, vals, rewards, done_flags, batches = sampled_mem
        # bootstrapping the last val

        if done_flags[-1]:
            last_value = 0.0
        else:
            with torch.no_grad():
                last_value = self.critic(states[-1]).item()


        
        # advantage function calc needs lists for calc
        advantages, returns = self.compute_gae(rewards, vals, done_flags, gamma = self.gamma, lam=self.gae_lambda, last_value=last_value)
        # turn the vals, rewards, advantages, and done_flags into tensors
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        vals = torch.tensor(vals, dtype=torch.float32).to(device)
        rewards = torch.tensor(rewards, dtype=torch.float32).to(device)
        done_flags = torch.tensor(done_flags, dtype=torch.float32).to(device)

        for _ in range(self.n_epochs):
            for batch in batches:
                state_batch = states[batch].detach().clone().float().to(device)
                action_batch = actions[batch].detach().clone().float().to(device)
                old_probs_batch = old_probs[batch].detach().clone().float().to(device)


                new_log_probs, entropy = self.actor.evaluate_actions(state_batch, action_batch)
                critic_value = self.critic(state_batch)
                critic_value = torch.squeeze(critic_value)


                prob_ratio = torch.exp(new_log_probs - old_probs_batch)

                weighted_probs = advantages[batch] * prob_ratio

                weighted_clipped_probs = torch.clamp(prob_ratio,1-self.policy_clip,
                                                        1+self.policy_clip) * advantages[batch]

                # normally it is positive but this is gradient ascent
                actor_loss = -torch.min(weighted_probs, weighted_clipped_probs).mean()

                actor_loss -= 0.01 * entropy.mean()

                # returns = advantages[batch] + vals[batch]

                critic_loss = self.mse(returns[batch], critic_value)

                total_loss = actor_loss + 0.5 * critic_loss



                # check if zero_grad -> backwards -> step or
                # step -> backward -> zero_grad 
                self.actor.opt.zero_grad()
                self.critic.opt.zero_grad()

                total_loss.backward()

                self.actor.opt.step()
                self.critic.opt.step()

        self.mem.clear_mem()






