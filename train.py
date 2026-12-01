import argparse
import os
from datetime import datetime

from go1_environment_ppo import *


def train(random_seed=0, env_kwargs={}, run_name="full"):
    torch.manual_seed(random_seed)
    np.random.seed(random_seed)

    # PARALLEL: num_envs copies of the environment, each in its own process
    envs = gym.vector.AsyncVectorEnv([lambda: make_env(**env_kwargs) for _ in range(num_envs)],
                                     autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)

    state_dim = envs.single_observation_space.shape[0]
    action_dim = envs.single_action_space.shape[0]

    log_f_name = log_path(run_name, random_seed)
    ckpt_path = checkpoint_path(run_name, random_seed)
    print("logging at : " + log_f_name + " | saving to : " + ckpt_path)

    ppo_agent = PPO(state_dim, action_dim, lr_actor, lr_critic, gamma, lam, K_epochs, eps_clip,
                    action_std, minibatch_size)

    start_time = datetime.now().replace(microsecond=0)
    log_f = open(log_f_name, "w+")
    log_f.write('episode,timestep,reward,length,velocity\n')
    print("======================================================================================================================================")
    print("Started training at (GMT) : ", start_time)
    print("======================================================================================================================================")

    print_running_reward, print_running_velocity,print_running_episodes = 0, 0, 0
    log_running_reward, log_running_length, log_running_velocity,log_running_episodes = 0, 0, 0, 0
    time_step, i_episode = 0, 0

    ep_reward = np.zeros(num_envs)  # PARALLEL: current episode reward of each environment
    ep_length = np.zeros(num_envs)
    ep_vx = np.zeros(num_envs)

    states, _ = envs.reset(seed=random_seed)

    # training loop
    while time_step <= max_training_timesteps:

        # select actions with policy (one per environment)
        actions = ppo_agent.select_action(states)
        states, rewards, terminated, truncated, info = envs.step(actions)
        dones = terminated | truncated

        # saving rewards and is_terminals (one value per environment)
        ppo_agent.buffer.rewards.append(rewards)
        ppo_agent.buffer.is_terminals.append(dones)

        time_step += num_envs
        ep_reward += rewards
        ep_length += 1

        vx = info["x_velocity"].copy()
        if "final_info" in info:
            done_mask = info["final_info"]["_x_velocity"]
            vx[done_mask] = info["final_info"]["x_velocity"][done_mask]
        ep_vx += vx

        # PARALLEL: an environment that finished an episode was already reset; record its episode
        for i in np.where(dones)[0]:
            ep_velocity = ep_vx[i] / ep_length[i]
            print_running_reward += ep_reward[i]
            print_running_velocity += ep_velocity
            print_running_episodes += 1
            log_running_reward += ep_reward[i]
            log_running_length += ep_length[i]
            log_running_velocity += ep_velocity
            log_running_episodes += 1
            ep_reward[i], ep_length[i], ep_vx[i] = 0, 0, 0
            i_episode += 1

        # update PPO agent
        if time_step % update_timestep < num_envs:
            ppo_agent.update(states)

            # decay action std of ouput action distribution
        if time_step % action_std_decay_freq < num_envs:
            ppo_agent.decay_action_std(action_std_decay_rate, min_action_std)

        # log in logging file
        if time_step % log_freq < num_envs and log_running_episodes > 0:
            log_f.write('{},{},{},{},{}\n'.format(i_episode, time_step,
                                               round(log_running_reward / log_running_episodes, 4),
                                               round(log_running_length / log_running_episodes, 1),
                                                  round(log_running_velocity / log_running_episodes, 4)))
            log_f.flush()
            log_running_reward, log_running_length,log_running_velocity, log_running_episodes = 0, 0, 0, 0

        # printing average reward
        if time_step % print_freq < num_envs and print_running_episodes > 0:
            print(
                "--------------------------------------------------------------------------------------------------------------------------------------")
            print("Episode: {}\tTimestep: {}\tAverage Reward: {:.2f}\tVelocity: {:.2f} m/s\taction_std : {}\tTime : {}".format(
                i_episode, time_step, print_running_reward / print_running_episodes,
                print_running_velocity / print_running_episodes,
                ppo_agent.action_std, datetime.now().replace(microsecond=0) - start_time))
            print_running_reward, print_running_velocity, print_running_episodes = 0, 0, 0
            print(
                "--------------------------------------------------------------------------------------------------------------------------------------")
        # save model weights
        if time_step % save_model_freq < num_envs:
            print("--------------------------------------------------------------------------------------------------------------------------------------")
            print("saving model at : " + ckpt_path)
            ppo_agent.save(ckpt_path)
            print("Elapsed Time  : ", datetime.now().replace(microsecond=0) - start_time)
            print("--------------------------------------------------------------------------------------------------------------------------------------")

    log_f.close()
    envs.close()
    ppo_agent.save(ckpt_path)

    # print total training time
    print(
        "=======================================================================================================================================")
    end_time = datetime.now().replace(microsecond=0)
    print("Started training at (GMT) : ", start_time)
    print("Finished training at (GMT) : ", end_time)
    print("Total training time  : ", end_time - start_time)
    print(
        "======================================================================================================================================")

    return ppo_agent

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="full", choices=list(RUNS))
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--all", action="store_true", help="train every run in RUNS for every seed in SEEDS")
    args = parser.parse_args()

    os.makedirs("PPO_logs", exist_ok=True)
    os.makedirs("PPO_preTrained", exist_ok=True)

    if args.all:
        for run_name, env_kwargs in RUNS.items():
            for s in SEEDS:
                if not os.path.exists(checkpoint_path(run_name, s)):
                    train(random_seed=s, **env_kwargs, run_name=run_name)
    else:
        train(random_seed=args.seed, env_kwargs=RUNS[args.run], run_name=args.run)

