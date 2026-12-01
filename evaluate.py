import argparse
import imageio
import pandas as pd
import matplotlib.pyplot as plt

from go1_environment_ppo import *

def test(run_name="full", seed=0, total_test_episodes=5):
    env = make_env(**RUNS[run_name])
    agent = load_agent(run_name, seed)

    rewards, lengths, speeds = [], [], []
    for ep in range(1, total_test_episodes + 1):
        state, _ = env.reset(seed=100 + ep)
        ep_reward, vx = 0, []
        for t in range(1, max_ep_len + 1):
            with torch.no_grad():
                action = agent.policy_old.actor(torch.FloatTensor(agent.obs_norm(state))).numpy()  # mean action
            state, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            vx.append(info["x_velocity"])
            if terminated or truncated:
                break
        rewards.append(ep_reward); lengths.append(t); speeds.append(np.mean(vx))
    env.close()
    print(f"{run_name:>10} seed {seed} | reward {np.mean(rewards):8.1f} | length {np.mean(lengths):6.0f} | "
          f"speed {np.mean(speeds):.2f} m/s | no fall {np.mean(np.array(lengths) == max_ep_len) * 100:.0f}%")
    return dict(run=run_name, seed=seed, reward=np.mean(rewards), length=np.mean(lengths),
                speed=np.mean(speeds), no_fall=np.mean(np.array(lengths) == max_ep_len))



##################### Rendering and plots ######################
class FollowCamera(gym.Wrapper):
    """Moves the render camera with the Go1 trunk so the robot stays in the frame."""
    def __init__(self, env, distance=2.0, elevation=-20.0, azimuth=135.0):
        super().__init__(env)
        self.distance = distance      # meters from the robot
        self.elevation = elevation    # degrees, negative = looking down
        self.azimuth = azimuth        # degrees around the robot: 90 = side view, 135 = front-side view

    def render(self):
        u = self.env.unwrapped
        cam = u.mujoco_renderer._get_viewer("rgb_array").cam
        cam.lookat[:] = u.data.xpos[1]          # aim at the trunk (body 1)
        cam.distance, cam.elevation, cam.azimuth = self.distance, self.elevation, self.azimuth
        return self.env.render()


def record_video(run_name="full", seed=0, episode_seed=0, max_steps=1000, **camera_kwargs):
    env = FollowCamera(make_env(render=True, **RUNS[run_name]), **camera_kwargs)
    agent = load_agent(run_name, seed)

    state, _ = env.reset(seed=episode_seed)
    frames = [env.render()]
    for t in range(1, max_steps + 1):
        with torch.no_grad():
            action = agent.policy_old.actor(torch.FloatTensor(agent.obs_norm(state))).numpy()
        state, reward, terminated, truncated, info = env.step(action)
        frames.append(env.render())
        if terminated or truncated:
            break
    env.close()

    os.makedirs("video", exist_ok=True)
    video_path = f"video/Go1_{run_name}_seed{seed}.mp4"
    imageio.mimsave(video_path, frames, fps=20)          # dt = 0.05 s, so 20 fps is real time
    print("saved", video_path)
    return video_path


def plot_runs(run_names, title, file_name):
    """Learning curves, mean ± std over the seeds that have a log file."""
    fig, ax = plt.subplots(1, 3, figsize=(18, 4))
    for run_name in run_names:
        curves = [pd.read_csv(log_path(run_name, s)) for s in SEEDS if os.path.exists(log_path(run_name, s))]
        if not curves:
            continue
        grid = np.linspace(0, min(c["timestep"].max() for c in curves), 200)
        for k, col in enumerate(["reward", "length", "velocity"]):
            if any(col not in c for c in curves):
                continue
            ys = np.array([np.interp(grid, c["timestep"], c[col].rolling(20, min_periods=1).mean()) for c in curves])
            ax[k].plot(grid, ys.mean(0), label=f"{run_name} ({len(curves)} seeds)")
            ax[k].fill_between(grid, ys.mean(0) - ys.std(0), ys.mean(0) + ys.std(0), alpha=0.25)
    ax[0].set_ylabel("Average episode reward")
    ax[1].set_ylabel("Average episode length")
    ax[2].set_ylabel("Average forward velocity (m/s)")
    for a in ax:
        a.set_xlabel("Timesteps"); a.grid(alpha=0.3); a.legend()
    fig.suptitle(title)
    plt.tight_layout()
    os.makedirs("PPO_figs", exist_ok=True)
    plt.savefig(f"PPO_figs/{file_name}.png")
    plt.close()
    print("saved", f"PPO_figs/{file_name}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", choices=list(RUNS))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()

    if args.run:
        test(args.run, args.seed)
        if not args.no_video:
            record_video(args.run, args.seed)
    else:
        # 1) test every trained run (forward speed is the fair metric: each run has its own reward)
        results = [test(r, s) for r in RUNS for s in SEEDS if os.path.exists(checkpoint_path(r, s))]
        df = pd.DataFrame(results)
        df.to_csv("results.csv", index=False)
        print("\nMean over seeds:")
        print(df.groupby("run")[["speed", "length", "no_fall", "reward"]].agg(["mean", "std"]).round(2))

        # 2) learning curves
        plot_runs(["full"], "PPO on Go1", "learning_curve_full")
        plot_runs(["full", "no_shaping"], "Ablation 1: reward shaping", "ablation_shaping")
        plot_runs(["w_vel1", "w_vel2", "full"], "Ablation 2: forward-velocity weight (full = w_vel 4)", "ablation_w_vel")

        # 3) one video per run (seed 0)
        if not args.no_video:
            for r in RUNS:
                if os.path.exists(checkpoint_path(r, 0)):
                    record_video(r, 0)
