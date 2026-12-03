import os
import numpy as np
import gymnasium as gym

import torch
import torch.nn as nn
from torch.distributions import MultivariateNormal

################################## set device ##################################

# set device to cpu or cuda
device = torch.device('cpu')
torch.set_num_threads(1) # leave the CPU cores to the environment processes

print("======================================================================================================================================")
print(f"Device set to : {device}")
print("======================================================================================================================================")

HERE = os.path.dirname(os.path.abspath(__file__))

################################## Environment ##################################

xml_file = os.path.join(HERE, "unitree_go1", "scene.xml")

class Go1Env(gym.Wrapper):
    def __init__(self, env, action_scale=0.3, w_vel=4.0, w_up=0.5, w_lat=0.5,w_rate=0.02,tutorial_reward=False,friction_range=None, mass_range= None):
        super().__init__(env)
        self.u = env.unwrapped
        self.tutorial_reward = tutorial_reward
        self.start_qpos = self.u.model.key_qpos[0].copy()    # standing pose from Menagerie
        self.start_ctrl = self.u.model.key_ctrl[0].copy()    # joint targets of that pose
        self.low, self.high = self.u.model.actuator_ctrlrange.T
        self.action_scale = action_scale
        self.w_vel, self.w_up, self.w_lat, self.w_rate = w_vel, w_up, w_lat, w_rate
        self.action_space = gym.spaces.Box(-1.0, 1.0, (12,), np.float32)

        # nominal physics for domain randomization & robustness sweeps
        self.base_friction = self.u.model.geom_friction.copy()
        self.base_trunk_mass = float(self.u.model.body_mass[1])
        self.friction_range = friction_range  # (0.4, 1.2) multiplier
        self.mass_range = mass_range  # (-1.0, 3.0) kg delta

    def reset(self, **kwargs):
        self.u.init_qpos[:] = self.start_qpos                # Ant-v5 adds reset noise around init_qpos
        self.prev_a = np.zeros(12)
        obs, info = self.env.reset(**kwargs)

        if self.friction_range is not None:
            scale = self.u.np_random.uniform(*self.friction_range)
            self.u.model.geom_friction[:, 0] = self.base_friction[:, 0] * scale
        if self.mass_range is not None:
            dm = self.u.np_random.uniform(*self.mass_range)
            self.u.model.body_mass[1] = self.base_trunk_mass + dm

        return obs, info

    def step(self, a):
        a = np.clip(a, -1.0, 1.0)
        target = np.clip(self.start_ctrl + self.action_scale * a, self.low, self.high)
        obs, env_reward, terminated, truncated, info = self.env.step(target)

        if self.tutorial_reward:
            return obs, env_reward, terminated, truncated, info

        up_z = self.u.data.xmat[1][8]                       # trunk z-axis . world z-axis
        reward = (self.w_vel * info["x_velocity"]
                  + info["reward_survive"]
                  + self.w_up * up_z
                  - self.w_lat * info["y_velocity"] ** 2
                  - self.w_rate * np.sum((a - self.prev_a) ** 2)
                  + info["reward_contact"])                 # already negative
        self.prev_a = a
        terminated = terminated or up_z < 0.5 # cos(60)=0.5
        return obs, reward, terminated, truncated, info

def make_env(render=False, tutorial_reward=False, **wrapper_kwargs):
    env = gym.make(
        "Ant-v5",
        xml_file=xml_file,  # tutorial_reward keeps the tutorial's weights for ablation
        forward_reward_weight=1 if tutorial_reward else 0,  # forward reward is computed in the wrapper
        ctrl_cost_weight=0.05 if tutorial_reward else 0,    # CHANGE: ||a||^2 is not effort for position actuators
        contact_cost_weight=5e-4, # Kept the same as the 'Ant' environment
        healthy_reward=1,         # Kept the same as the 'Ant' environment
        main_body=1,              # Represents the "trunk" of the 'Go1' robot
        healthy_z_range=(0.195, 0.75),  # set to avoid steps where the robot has fallen or jumped too high
        include_cfrc_ext_in_observation=True, # kept the same as 'Ant' environment
        exclude_current_positions_from_observation=False, # kept the same as 'Ant' environment
        reset_noise_scale=0.1,    # Set to avoid policy overfitting
        frame_skip=25,            # dt = 0.05 s -> frame_skip * model.opt.timestep (0.002)
        max_episode_steps=1000,   # Kept at 1,000
        render_mode="rgb_array" if render else None,
    )
    return Go1Env(env, tutorial_reward=tutorial_reward, **wrapper_kwargs)

################################## PPO ##################################

# ----------------- Rollout Buffer -----------------
class RolloutBuffer:
    def __init__(self):
        self.actions = []
        self.states = []
        self.logprobs = []
        self.rewards = []
        self.state_values = []
        self.is_terminals = []


    def clear(self):
        del self.actions[:]
        del self.states[:]
        del self.logprobs[:]
        del self.rewards[:]
        del self.state_values[:]
        del self.is_terminals[:]

# ----------------- Normalizing observations -----------------
class IdentityNorm:
    def __init__(self, dim):
        self.mean = np.zeros(dim)
        self.var = np.ones(dim)

    def update(self, x):
        pass

    def __call__(self, x):
        return np.asarray(x, dtype=np.float32)

class RunningNorm:
    def __init__(self, dim):
        self.mean = np.zeros(dim)
        self.var = np.ones(dim)
        self.count = 1e-4

    def update(self, x):                     # x: one observation
        self.count += 1
        delta = x - self.mean
        self.mean = self.mean + delta / self.count
        self.var = self.var + (delta * (x - self.mean) - self.var) / self.count

    def __call__(self, x):
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -10, 10)

# ----------------- Actor Critic networks -----------------
class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim, action_std_init, hidden=256):
        super(ActorCritic, self).__init__()

        self.action_dim = action_dim
        self.action_var = torch.full((action_dim,), action_std_init * action_std_init).to(device)

        # actor
        self.actor = nn.Sequential(
                        nn.Linear(state_dim, hidden),
                        nn.Tanh(),
                        nn.Linear(hidden, hidden),
                        nn.Tanh(),
                        nn.Linear(hidden, action_dim),
                        nn.Tanh()
                    )
        # critic
        self.critic = nn.Sequential(
                        nn.Linear(state_dim, hidden),
                        nn.Tanh(),
                        nn.Linear(hidden, hidden),
                        nn.Tanh(),
                        nn.Linear(hidden, 1)
                    )

    def set_action_std(self, new_action_std):
        self.action_var = torch.full((self.action_dim,), new_action_std * new_action_std).to(device)

    def act(self, state):
        action_mean = self.actor(state)
        cov_mat = torch.diag(self.action_var).unsqueeze(dim=0)
        dist = MultivariateNormal(action_mean, cov_mat) # Normal distribution

        action = dist.sample()        # sample an action from distribution
        action_logprob = dist.log_prob(action)
        state_val = self.critic(state)

        return action.detach(), action_logprob.detach(), state_val.detach()  # returns actions, probaility and state value

    def evaluate(self, state, action):
        action_mean = self.actor(state)
        action_var = self.action_var.expand_as(action_mean)
        cov_mat = torch.diag_embed(action_var).to(device)
        dist = MultivariateNormal(action_mean, cov_mat)

        action_logprobs = dist.log_prob(action)
        dist_entropy = dist.entropy()
        state_values = self.critic(state)

        return action_logprobs, state_values, dist_entropy

# ----------------- PPO Algorithm -----------------

class PPO:
    def __init__(self, state_dim, action_dim, lr_actor, lr_critic, gamma, lam, K_epochs, eps_clip, action_std_init=0.6,
                 minibatch_size=500, use_obs_norm=True):

        self.action_std = action_std_init

        self.gamma = gamma
        self.lam = lam
        self.eps_clip = eps_clip
        self.K_epochs = K_epochs
        self.minibatch_size = minibatch_size

        self.buffer = RolloutBuffer()
        self.use_obs_norm = use_obs_norm
        self.obs_norm = RunningNorm(state_dim) if use_obs_norm else IdentityNorm(state_dim)

        self.policy = ActorCritic(state_dim, action_dim, action_std_init).to(device)
        self.optimizer = torch.optim.Adam([
            {'params': self.policy.actor.parameters(), 'lr': lr_actor},
            {'params': self.policy.critic.parameters(), 'lr': lr_critic}
        ])

        self.policy_old = ActorCritic(state_dim, action_dim, action_std_init).to(device)
        self.policy_old.load_state_dict(self.policy.state_dict())

        self.MseLoss = nn.MSELoss()

    def set_action_std(self, new_action_std):
        self.action_std = new_action_std
        self.policy.set_action_std(new_action_std)
        self.policy_old.set_action_std(new_action_std)

    def decay_action_std(self, action_std_decay_rate, min_action_std):
        # print( "--------------------------------------------------------------------------------------------------------------------------------------")
        self.action_std = self.action_std - action_std_decay_rate
        self.action_std = round(self.action_std, 4)
        if (self.action_std <= min_action_std):
            self.action_std = min_action_std
        #     print("setting actor output action_std to min_action_std : ", self.action_std)
        # else:
        #     print("setting actor output action_std to : ", self.action_std)
        self.set_action_std(self.action_std)
        # print("--------------------------------------------------------------------------------------------------------------------------------------")

    # Modified for PARALLEL implementation: states shape (num_envs, 115)
    def select_action(self, states):
        for s in states:
            self.obs_norm.update(s)
        states = torch.FloatTensor(self.obs_norm(states)).to(device)
        with torch.no_grad():
            actions, action_logprobs, state_vals = self.policy_old.act(states)

        self.buffer.states.append(states)  # (num_envs,115)
        self.buffer.actions.append(actions)  # (num_envs,115)
        self.buffer.logprobs.append(action_logprobs)  # (num_envs,115)
        self.buffer.state_values.append(state_vals.squeeze(-1))  # (num_envs,)

        return actions.detach().cpu().numpy()  # (num_envs, 12)

    def compute_gae(self, rews, vals, dones, last_value, gamma=0.99, lam=0.97):
        """
        Generalized Advantage Estimation (GAE):
        adv_t = sum_{l>=0} (gamma*lam)^l * delta_{t+l},
        where delta_t = r_t + gamma * (1 - d_t) * V(s_{t+1}) - V(s_t).

        This implementation rolls backward over a fixed-length batch;
        it stops bootstrapping across episode boundaries using `dones`.

        FOR PARALLEL: rews, vals, dones have shape (T, num_envs) and last_value has
        shape (num_envs,). Every line below works element-wise, so all
        environments are handled at once, each with its own episode boundaries.
        """
        T = rews.shape[0]

        adv = torch.zeros_like(rews)
        last = torch.zeros_like(rews[0])

        for t in reversed(range(T)):
            next_val = vals[t + 1] if t + 1 < T else last_value  # CHANGE: bootstrap the last step
            next_nonterm = 1.0 - dones[t]  # CHANGE: dones[t], not dones[t+1]

            delta = rews[t] + gamma * next_val * next_nonterm - vals[t]
            last = delta + gamma * lam * next_nonterm * last
            adv[t] = last

        ret = adv + vals
        return adv, ret

    def update(self, next_state):
        # value of the state after the last stored step (for bootstrapping)
        with torch.no_grad():
            last_value = self.policy_old.critic(torch.FloatTensor(self.obs_norm(next_state)).to(device)).squeeze(-1)

        # convert list to tensor shape (T,num_envs, ...)
        rewards = torch.tensor(np.array(self.buffer.rewards), dtype=torch.float32).to(device)
        state_values = torch.stack(self.buffer.state_values, dim=0)
        is_terminals = torch.tensor(np.array(self.buffer.is_terminals), dtype=torch.float32).to(device)
        advantages, returns = self.compute_gae(rewards, state_values, is_terminals, last_value, self.gamma, self.lam)

        # FOR PARALLEL: flatten (T, num_envs) into one batch of T*num_envs
        old_states = torch.stack(self.buffer.states, dim=0).flatten(0, 1).detach()
        old_actions = torch.stack(self.buffer.actions, dim=0).flatten(0, 1).detach()
        old_logprobs = torch.stack(self.buffer.logprobs, dim=0).flatten(0, 1).detach()
        advantages, returns = advantages.flatten(), returns.flatten()

        # Optimize policy for K epochs
        N = len(old_states)
        for _ in range(self.K_epochs):
            perm = torch.randperm(N)  # CHANGE: shuffle into minibatches
            for start in range(0, N, self.minibatch_size):
                idx = perm[start:start + self.minibatch_size]

                # Evaluating old actions and values
                logprobs, state_values, dist_entropy = self.policy.evaluate(old_states[idx], old_actions[idx])
                state_values = torch.squeeze(state_values)

                # Finding the ratio (pi_theta / pi_theta_old)
                ratios = torch.exp(logprobs - old_logprobs[idx])

                # CHANGE: normalize advantages
                adv = advantages[idx]
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)

                # Finding Surrogate Loss
                surr1 = ratios * adv
                surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * adv

                # final loss of clipped objective PPO
                loss = -torch.min(surr1, surr2) + 0.5 * self.MseLoss(state_values, returns[idx]) - 0.01 * dist_entropy

                # take gradient step
                self.optimizer.zero_grad()
                loss.mean().backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)  # CHANGE: gradient clipping
                self.optimizer.step()
        # Copy new weights into old policy
        self.policy_old.load_state_dict(self.policy.state_dict())

        # clear buffer
        self.buffer.clear()

    def save(self, checkpoint_path):
        torch.save({'policy': self.policy_old.state_dict(),
                    'obs_mean': self.obs_norm.mean, 'obs_var': self.obs_norm.var,
                    'use_obs_norm': self.use_obs_norm}, checkpoint_path)

    def load(self, checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        self.policy_old.load_state_dict(ckpt['policy'])
        self.policy.load_state_dict(ckpt['policy'])
        self.use_obs_norm = ckpt.get('use_obs_norm', True)  # backward-compatible
        self.obs_norm = RunningNorm(len(ckpt['obs_mean'])) if self.use_obs_norm else IdentityNorm(len(ckpt['obs_mean']))
        self.obs_norm.mean, self.obs_norm.var = ckpt['obs_mean'], ckpt['obs_var']


####### initialize environment hyperparameters ######
env_name = "Go1"

max_ep_len = 1000                    # max timesteps in one episode
max_training_timesteps = int(2e6)   # break training loop if timeteps > max_training_timesteps

print_freq = max_ep_len * 100     # print avg reward in the interval (in num timesteps)
log_freq = max_ep_len * 2       # log avg reward in the interval (in num timesteps)
save_model_freq = int(5e5)      # save model frequency (in num timesteps)

action_std = 0.4
action_std_decay_rate = 0.001
min_action_std = 0.2
action_std_decay_freq = 5*max_ep_len
#####################################################


################ PPO hyperparameters ################
update_timestep = max_ep_len * 4      # update policy every n timesteps
K_epochs = 10               # update policy for K epochs 10 epochs x 8 minibatches = 80 steps per update
minibatch_size = 500
eps_clip = 0.2              # clip parameter for PPO
gamma = 0.99                # discount factor
lam = 0.95

lr_actor = 0.0003       # learning rate for actor network
lr_critic = 0.001       # learning rate for critic network

num_envs = 16        # Number of environments running in parallel

#####################################################

################ EXPERIMENTS  ################
RUNS = {
    "full":       dict(),                                  # main setting, w_vel = 4
    "no_shaping": dict(tutorial_reward=True),              # ablation 1: no reward shaping
    "w_vel1":     dict(w_vel=1.0),                         # ablation 2
    "w_vel2":     dict(w_vel=2.0),                         # ablation 2
    "no_obs_norm": dict(use_obs_norm=False),                                    # 2B2
    "full_dr":     dict(friction_range=(0.4, 1.2), mass_range=(-1.0, 3.0)),
}

PPO_KEYS = {"use_obs_norm", "lam"}

SEEDS = [0, 1, 2, 3, 4]

def split_kwargs(cfg):
    ppo_kw = {k: v for k, v in cfg.items() if k in PPO_KEYS}
    env_kw = {k: v for k, v in cfg.items() if k not in PPO_KEYS}
    return env_kw, ppo_kw

def checkpoint_path(run_name, seed):
    return f"PPO_preTrained/PPO_{env_name}_{run_name}_seed{seed}.pth"


def log_path(run_name, seed):
    return f"PPO_logs/PPO_{env_name}_{run_name}_seed{seed}.csv"


def load_agent(run_name, seed):
    agent = PPO(115, 12, lr_actor, lr_critic, gamma, lam, K_epochs, eps_clip)
    agent.load(checkpoint_path(run_name, seed))
    return agent