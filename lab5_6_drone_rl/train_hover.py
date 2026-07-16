"""Lab 5.6 Part A - Train a hover policy with gym-pybullet-drones (CPU-friendly).

Wraps HoverAviary (which uses a (1, N) multi-drone observation/action shape
in the installed package version) into flat 1D spaces so it plugs directly
into Stable-Baselines3's MlpPolicy.

Falls back to LunarLanderContinuous-v2 if gym-pybullet-drones is not
installed, matching the module's fallback behaviour.
"""
import numpy as np
import matplotlib.pyplot as plt
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO

TIMESTEPS = 80_000


class FlattenAviary(gym.Wrapper):
    """Flattens gym-pybullet-drones' (1, N) obs/action spaces to 1D."""

    def __init__(self, env):
        super().__init__(env)
        obs_shape = env.observation_space.shape
        act_shape = env.action_space.shape
        self.observation_space = spaces.Box(
            low=env.observation_space.low.flatten(),
            high=env.observation_space.high.flatten(),
            dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=env.action_space.low.flatten(),
            high=env.action_space.high.flatten(),
            dtype=np.float32,
        )
        self._act_shape = act_shape

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return obs.flatten().astype(np.float32), info

    def step(self, action):
        action = np.asarray(action, dtype=np.float32).reshape(self._act_shape)
        obs, reward, terminated, truncated, info = self.env.step(action)
        reward = float(np.asarray(reward).flatten()[0])
        terminated = bool(np.asarray(terminated).flatten()[0])
        truncated = bool(np.asarray(truncated).flatten()[0])
        return obs.flatten().astype(np.float32), reward, terminated, truncated, info


try:
    from gym_pybullet_drones.envs import HoverAviary
    from gym_pybullet_drones.utils.enums import DroneModel, Physics
    base_env = HoverAviary(
        drone_model=DroneModel.CF2X,
        physics=Physics.PYB,
        gui=False,
        record=False,
    )
    env = FlattenAviary(base_env)
    sim_name = "gym-pybullet-drones"
    ALT_INDEX = 2  # x, y, z, ... in the flattened observation
except ImportError:
    env = gym.make("LunarLanderContinuous-v2")
    sim_name = "LunarLanderContinuous-v2 (fallback -- install gym-pybullet-drones)"
    ALT_INDEX = 1
    print("WARNING: using LunarLander fallback. Install gym-pybullet-drones for real drone RL.")

print(f"Sim: {sim_name}")
print(f"Obs space: {env.observation_space}")
print(f"Act space: {env.action_space}")

model = PPO("MlpPolicy", env, learning_rate=3e-4,
            n_steps=1024, batch_size=64, n_epochs=5,
            gamma=0.99, verbose=1)
print(f"Training for {TIMESTEPS} timesteps...")
model.learn(total_timesteps=TIMESTEPS)
model.save("pybullet_hover_ppo")
print("Saved: pybullet_hover_ppo.zip")

obs, _ = env.reset(seed=42)
rewards, altitudes = [], []
for _ in range(500):
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    rewards.append(float(reward))
    altitudes.append(float(obs[ALT_INDEX]))
    if terminated or truncated:
        obs, _ = env.reset()
env.close()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
fig.suptitle(f"PPO Hover Policy Evaluation ({sim_name})")

w = 25
ax1.plot(rewards, alpha=0.2, color="steelblue")
if len(rewards) >= w:
    ax1.plot(np.convolve(rewards, np.ones(w) / w, "valid"), color="steelblue", lw=2)
ax1.set(title="Step Reward", xlabel="Step", ylabel="Reward")
ax1.grid(alpha=0.3)

ax2.plot(altitudes, color="darkorange")
ax2.axhline(1.0, color="green", ls="--", lw=1.5, label="Target: 1.0 m")
ax2.set(title="Altitude During Evaluation", xlabel="Step", ylabel="z (m)")
ax2.legend()
ax2.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("part_a_hover_eval.png", dpi=150)
print("Saved: part_a_hover_eval.png")
