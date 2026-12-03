import argparse
import imageio
import pandas as pd
import matplotlib.pyplot as plt

from go1_environment_ppo import *


def quat_to_rpy(q):
    """MuJoCo quaternion [w, x, y, z] -> (roll, pitch, yaw) in radians."""
    w, x, y, z = q
    roll  = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1.0, 1.0))
    yaw   = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw

def test(run_name="full", seed=0, total_test_episodes=5):
    env_kw, _ = split_kwargs(RUNS[run_name])
    # Disable DR during nominal evaluation so all policies are judged on the same nominal physics
    env_kw.pop("friction_range", None)
    env_kw.pop("mass_range", None)
    env = make_env(**env_kw)
    agent = load_agent(run_name, seed)

    u = env.unwrapped
    total_mass = float(np.sum(u.model.body_mass))
    dt = u.dt  # 0.05 s

    metrics = {k: [] for k in ["reward", "length", "speed", "lat_drift",
                               "rms_roll", "rms_pitch", "act_smooth", "cot"]}

    for ep in range(1, total_test_episodes + 1):
        state, _ = env.reset(seed=100 + ep)
        x0 = float(u.data.qpos[0])
        ep_reward, vx, rolls, pitches, y_abs, da_sq = 0.0, [], [], [], [], []
        energy = 0.0
        prev_a = None

        for t in range(1, max_ep_len + 1):
            with torch.no_grad():
                action = agent.policy_old.actor(torch.FloatTensor(agent.obs_norm(state))).numpy()  # mean action
            state, reward, terminated, truncated, info = env.step(action)

            ep_reward += reward
            vx.append(info["x_velocity"])
            y_abs.append(abs(float(u.data.qpos[1])))

            roll, pitch, _ = quat_to_rpy(u.data.qpos[3:7])
            rolls.append(roll)
            pitches.append(pitch)

            if prev_a is not None:
                da_sq.append(float(np.mean((action - prev_a) ** 2)))
            prev_a = action.copy()

            # Mechanical work: sum(|tau_i * qdot_i|) * dt
            tau = u.data.actuator_force[:12]
            qdot = u.data.qvel[6:18]
            energy += float(np.sum(np.abs(tau * qdot))) * dt

            if terminated or truncated:
                break
        dx = max(float(u.data.qpos[0]) - x0, 1e-3)
        cot = energy / (total_mass * 9.81 * dx)

        metrics["reward"].append(ep_reward)
        metrics["length"].append(t)
        metrics["speed"].append(np.mean(vx))
        metrics["lat_drift"].append(np.mean(y_abs))
        metrics["rms_roll"].append(np.degrees(np.sqrt(np.mean(np.square(rolls)))))
        metrics["rms_pitch"].append(np.degrees(np.sqrt(np.mean(np.square(pitches)))))
        metrics["act_smooth"].append(np.mean(da_sq) if da_sq else 0.0)
        metrics["cot"].append(cot)
    env.close()
    no_fall = float(np.mean(np.array(metrics["length"]) == max_ep_len))
    print(f"{run_name:>11} s{seed} | v={np.mean(metrics['speed']):.2f} m/s | "
          f"no_fall={no_fall * 100:3.0f}% | |y|={np.mean(metrics['lat_drift']):.2f}m | "
          f"roll={np.mean(metrics['rms_roll']):.1f}° | smooth={np.mean(metrics['act_smooth']):.4f} | "
          f"CoT={np.mean(metrics['cot']):.2f}")

    out = dict(run=run_name, seed=seed, no_fall=no_fall)
    out.update({k: float(np.mean(v)) for k, v in metrics.items()})
    return out

def eval_perturbed(run_name, seed, friction_scale=1.0, extra_mass=0.0,
                   push_vel=0.0, push_interval=100, n_episodes=5):
    env_kw, _ = split_kwargs(RUNS[run_name])
    env_kw.pop("friction_range", None)
    env_kw.pop("mass_range", None)
    env = make_env(**env_kw)
    agent = load_agent(run_name, seed)
    u = env.unwrapped

    # Apply perturbation to nominal physics
    u.model.geom_friction[:, 0] = env.base_friction[:, 0] * friction_scale
    u.model.body_mass[1] = env.base_trunk_mass + extra_mass

    lengths, speeds = [], []
    for ep in range(1, n_episodes + 1):
        state, _ = env.reset(seed=200 + ep)
        vx = []
        for t in range(1, max_ep_len + 1):
            if push_vel > 0.0 and t % push_interval == 0:
                sign = 1.0 if (t // push_interval) % 2 == 0 else -1.0
                u.data.qvel[1] += sign * push_vel  # lateral velocity impulse (m/s)
            with torch.no_grad():
                action = agent.policy_old.actor(torch.FloatTensor(agent.obs_norm(state))).numpy()
            state, _, terminated, truncated, info = env.step(action)
            vx.append(info["x_velocity"])
            if terminated or truncated:
                break
        lengths.append(t)
        speeds.append(np.mean(vx))

    env.close()
    return float(np.mean(np.array(lengths) == max_ep_len)), float(np.mean(speeds))


def run_robustness_suite(run_names=("full", "no_shaping", "w_vel1", "full_dr"), seeds=SEEDS):
    sweeps = {
        "push_vel":       ("External Push (m/s)",     [0.0, 0.5, 1.0, 1.5, 2.0]),
        "friction_scale": ("Friction Multiplier",     [0.3, 0.5, 0.75, 1.0, 1.5]),
        "extra_mass":     ("Added Trunk Payload (kg)", [0.0, 1.0, 2.0, 3.0, 5.0]),
    }

    rows = []
    for run_name in run_names:
        avail_seeds = [s for s in seeds if os.path.exists(checkpoint_path(run_name, s))]
        if not avail_seeds:
            continue
        for param, (_, values) in sweeps.items():
            for val in values:
                kw = {param: val}
                for s in avail_seeds:
                    surv, spd = eval_perturbed(run_name, s, **kw)
                    rows.append(dict(run=run_name, seed=s, sweep=param, value=val,
                                     survival=surv, speed=spd))

    df = pd.DataFrame(rows)
    df.to_csv("robustness.csv", index=False)

    # Plot survival rate across all 3 perturbations
    fig, axes = plt.subplots(1, 3, figsize=(16, 4), sharey=True)
    for ax, (param, (xlabel, _)) in zip(axes, sweeps.items()):
        sub = df[df["sweep"] == param]
        for run_name in run_names:
            rsub = sub[sub["run"] == run_name]
            if rsub.empty:
                continue
            g = rsub.groupby("value")["survival"].agg(["mean", "std"]).reset_index()
            ax.plot(g["value"], g["mean"] * 100, marker="o", label=run_name)
            ax.fill_between(g["value"],
                            np.clip((g["mean"] - g["std"]) * 100, 0, 100),
                            np.clip((g["mean"] + g["std"]) * 100, 0, 100), alpha=0.2)
        ax.set_xlabel(xlabel)
        ax.grid(alpha=0.3)
        ax.legend()
    axes[0].set_ylabel("No-Fall Survival Rate (%)")
    fig.suptitle("Zero-Shot Robustness Evaluation")
    plt.tight_layout()
    os.makedirs("PPO_figs", exist_ok=True)
    plt.savefig("PPO_figs/robustness.png", dpi=150)
    plt.close()
    print("saved robustness.csv and PPO_figs/robustness.png")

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
    env_kw, _ = split_kwargs(RUNS[run_name])
    env_kw.pop("friction_range", None)
    env_kw.pop("mass_range", None)
    env = FollowCamera(make_env(render=True, **env_kw), **camera_kwargs)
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

def record_perturbed_video(run_name="full", seed=0, extra_mass=0.0, push_vel=0.0,
                           friction_scale=1.0, push_interval=100,
                           episode_seed=201, max_steps=1000, **camera_kwargs):
    """Record a deterministic rollout under mass, push, or friction perturbations."""
    env_kw, _ = split_kwargs(RUNS[run_name])
    env_kw.pop("friction_range", None)
    env_kw.pop("mass_range", None)
    env = FollowCamera(make_env(render=True, **env_kw), **camera_kwargs)
    agent = load_agent(run_name, seed)
    u = env.unwrapped

    # env.env is Go1Env (holds base_friction and base_trunk_mass)
    u.model.geom_friction[:, 0] = env.env.base_friction[:, 0] * friction_scale
    u.model.body_mass[1] = env.env.base_trunk_mass + extra_mass

    state, _ = env.reset(seed=episode_seed)
    frames = [env.render()]
    for t in range(1, max_steps + 1):
        if push_vel > 0.0 and t % push_interval == 0:
            sign = 1.0 if (t // push_interval) % 2 == 0 else -1.0
            u.data.qvel[1] += sign * push_vel
        with torch.no_grad():
            action = agent.policy_old.actor(torch.FloatTensor(agent.obs_norm(state))).numpy()
        state, _, terminated, truncated, _ = env.step(action)
        frames.append(env.render())
        if terminated or truncated:
            break
    env.close()

    os.makedirs("video", exist_ok=True)
    tag = f"m{extra_mass}_p{push_vel}_f{friction_scale}"
    video_path = f"video/Go1_{run_name}_s{seed}_{tag}.mp4"
    imageio.mimsave(video_path, frames, fps=20)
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
    parser.add_argument("--robustness", action="store_true")
    parser.add_argument("--perturbed-video", action="store_true",
                        help="record a video with custom mass/push/friction perturbations")
    parser.add_argument("--extra-mass", type=float, default=0.0)
    parser.add_argument("--push-vel", type=float, default=0.0)
    parser.add_argument("--friction-scale", type=float, default=1.0)
    parser.add_argument("--episode-seed", type=int, default=201)
    args = parser.parse_args()

    if args.robustness:
        run_robustness_suite()
    elif args.perturbed_video:
        if not args.run:
            raise ValueError("Specify --run when using --perturbed-video.")
        record_perturbed_video(
            run_name=args.run,
            seed=args.seed,
            extra_mass=args.extra_mass,
            push_vel=args.push_vel,
            friction_scale=args.friction_scale,
            episode_seed=args.episode_seed,
        )
    elif args.run:
        test(args.run, args.seed)
        if not args.no_video:
            record_video(args.run, args.seed)
    else:
        results = [test(r, s) for r in RUNS for s in SEEDS if os.path.exists(checkpoint_path(r, s))]
        df = pd.DataFrame(results)
        df.to_csv("results.csv", index=False)
        print("\nMean over seeds:")
        print(df.groupby("run")[["speed", "length", "no_fall", "reward"]].agg(["mean", "std"]).round(2))

        plot_runs(["full"], "PPO on Go1", "learning_curve_full")
        plot_runs(["full", "no_shaping"], "Ablation 1: reward shaping", "ablation_shaping")
        plot_runs(["w_vel1", "w_vel2", "full"], "Ablation 2: forward-velocity weight (full = w_vel 4)", "ablation_w_vel")
        plot_runs(["full", "no_obs_norm"], "Ablation 3: observation normalization", "ablation_obs_norm")
        plot_runs(["full", "full_dr"], "Nominal vs. Domain Randomization", "ablation_dr")

        if not args.no_video:
            for r in RUNS:
                if os.path.exists(checkpoint_path(r, 0)):
                    record_video(r, 0)