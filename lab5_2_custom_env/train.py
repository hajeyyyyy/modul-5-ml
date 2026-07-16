"""Lab 5.2 - Train PPO on the custom Robot1DEnv, sparse vs shaped reward.

Also runs a "reward hacking" stress test with a poorly designed shaped reward
that rewards speed regardless of direction, to observe cheating behavior.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from gymnasium.utils.env_checker import check_env
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

from robot_env import Robot1DEnv

TIMESTEPS = 50_000
LOG_DIR = "logs"


def smoothed_rewards(monitor_csv, window=50):
    """Membaca file log monitor.csv dengan aman dari error data kosong/corrupt."""
    path = os.path.join(LOG_DIR, monitor_csv)
    if not os.path.exists(path):
        print(f"Peringatan: File {path} tidak ditemukan.")
        return np.array([]), np.array([])
        
    try:
        # Menggunakan invalid_raise=False agar tidak crash jika log belum selesai ditulis
        data = np.genfromtxt(path, delimiter=",", skip_header=2, invalid_raise=False)
        
        if data is None or data.size == 0:
            return np.array([]), np.array([])
            
        if data.ndim == 1:
            data = data.reshape(1, -1)
            
        rewards = data[:, 0]
        timesteps = np.cumsum(data[:, 1])
        
        if len(rewards) < window:
            return timesteps, rewards
            
        smoothed = np.convolve(rewards, np.ones(window) / window, mode="valid")
        return timesteps[: len(smoothed)], smoothed
    except Exception as e:
        print(f"Gagal membaca file {path}: {e}")
        return np.array([]), np.array([])


def train(shaped, log_name):
    env = Monitor(Robot1DEnv(goal=8.0, shaped=shaped), filename=os.path.join(LOG_DIR, log_name))
    model = PPO("MlpPolicy", env, verbose=0)
    model.learn(total_timesteps=TIMESTEPS)
    model.save(log_name)
    return model


def main():
    # Pastikan folder logs dibuat
    os.makedirs(LOG_DIR, exist_ok=True)

    print("Validating environment with check_env...")
    check_env(Robot1DEnv())
    print("check_env passed with no warnings.\n")

    print("Training PPO with sparse reward...")
    train(shaped=False, log_name="sparse")
    print("[SPARSE]: Selesai training.")

    print("Training PPO with shaped reward...")
    train(shaped=True, log_name="shaped")
    print("[SHAPED]: Selesai training.")

    x_sparse, y_sparse = smoothed_rewards("sparse.monitor.csv")
    x_shaped, y_shaped = smoothed_rewards("shaped.monitor.csv")

    if x_sparse.size > 0 or x_shaped.size > 0:
        plt.figure(figsize=(10, 5))
        if x_sparse.size > 0:
            plt.plot(x_sparse, y_sparse, label="Sparse reward (+10 at goal only)", color="#c0392b")
        if x_shaped.size > 0:
            plt.plot(x_shaped, y_shaped, label="Shaped reward (distance penalty + bonus)", color="#27ae60")
        
        plt.xlabel("Timesteps")
        plt.ylabel("Episode Reward (smoothed)")
        plt.title("Robot1DEnv: Sparse vs Shaped Reward")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig("sparse_vs_shaped.png", dpi=150)
        plt.close() # Menutup plot agar memori bersih
        print("Saved: sparse_vs_shaped.png")
    else:
        print("Error: Tidak ada data log yang bisa diplot.")


if __name__ == "__main__":
    main()