import os
import time
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.evaluation import evaluate_policy

TIMESTEPS = 50_000
LOG_DIR = "logs"


def make_env(log_name):
    """Membuat environment CartPole dengan wrapper Monitor untuk logging."""
    env = gym.make("CartPole-v1")
    return Monitor(env, filename=os.path.join(LOG_DIR, log_name))


def train_and_time(algo_cls, algo_name, **kwargs):
    """Melatih model, menghitung durasi training, dan menyimpan model."""
    env = make_env(algo_name)
    model = algo_cls("MlpPolicy", env, verbose=0, **kwargs)
    
    start = time.time()
    model.learn(total_timesteps=TIMESTEPS)
    elapsed = time.time() - start
    
    model.save(f"{algo_name}_cartpole")
    print(f"[{algo_name.upper()}]: Selesai training {TIMESTEPS} steps dalam {elapsed:.1f}s")
    return model


def smoothed_rewards(monitor_csv, window=50):
    """Membaca file log monitor.csv dengan aman dan menghitung moving average."""
    path = os.path.join(LOG_DIR, monitor_csv)
    if not os.path.exists(path):
        print(f"Peringatan: File {path} tidak ditemukan.")
        return np.array([]), np.array([])
        
    try:
        # Menggunakan invalid_raise=False untuk menghindari crash jika ada baris korup/kosong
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


def evaluate(model, n_episodes=10):
    """Mengevaluasi performa model pada environment bersih."""
    env = gym.make("CartPole-v1")
    mean_r, std_r = evaluate_policy(model, env, n_eval_episodes=n_episodes)
    env.close()
    return mean_r, std_r


def main():
    # Pastikan direktori log sudah ada
    os.makedirs(LOG_DIR, exist_ok=True)

    # -------------------------------------------------------------
    # EKSPERIMEN 1: Perbandingan Dasar DQN vs PPO
    # -------------------------------------------------------------
    print("\n=== Eksperimen 1: DQN vs PPO ===")
    dqn_model = train_and_time(DQN, "dqn")
    ppo_model = train_and_time(PPO, "ppo")

    dqn_x, dqn_y = smoothed_rewards("dqn.monitor.csv")
    ppo_x, ppo_y = smoothed_rewards("ppo.monitor.csv")

    if dqn_x.size > 0 and ppo_x.size > 0:
        plt.figure(figsize=(10, 5))
        plt.plot(dqn_x, dqn_y, label="DQN", color="#e67e22")
        plt.plot(ppo_x, ppo_y, label="PPO", color="#003366")
        plt.xlabel("Timesteps")
        plt.ylabel("Episode Reward (smoothed, window=50)")
        plt.title("DQN vs PPO on CartPole-v1")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig("dqn_vs_ppo.png", dpi=150)
        plt.close()
        print("Grafik Tersimpan: dqn_vs_ppo.png")

    # Evaluasi dasar
    dqn_mean, dqn_std = evaluate(dqn_model)
    ppo_mean, ppo_std = evaluate(ppo_model)
    print("\n=== Hasil Evaluasi Eksperimen 1 (10 Episodes) ===")
    print(f"DQN : {dqn_mean:.1f} +/- {dqn_std:.1f}")
    print(f"PPO : {ppo_mean:.1f} +/- {ppo_std:.1f}")

    # -------------------------------------------------------------
    # EKSPERIMEN 2: PPO Gamma Ablation (0.9 vs 0.99)
    # -------------------------------------------------------------
    print("\n=== Eksperimen 2: Gamma Ablation (PPO) ===")
    train_and_time(PPO, "ppo_gamma09", gamma=0.9)
    train_and_time(PPO, "ppo_gamma099", gamma=0.99)

    x_low, y_low = smoothed_rewards("ppo_gamma09.monitor.csv")
    x_high, y_high = smoothed_rewards("ppo_gamma099.monitor.csv")

    if x_low.size > 0 and x_high.size > 0:
        plt.figure(figsize=(10, 5))
        plt.plot(x_low, y_low, label="gamma=0.9 (short-sighted)", color="#c0392b")
        plt.plot(x_high, y_high, label="gamma=0.99 (far-sighted)", color="#27ae60")
        plt.xlabel("Timesteps")
        plt.ylabel("Episode Reward (smoothed)")
        plt.title("PPO Gamma Ablation on CartPole-v1")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig("gamma_ablation.png", dpi=150)
        plt.close()
        print("Grafik Tersimpan: gamma_ablation.png")

    # -------------------------------------------------------------
    # EKSPERIMEN 3: DQN Epsilon Ablation (0.01 vs 0.1)
    # -------------------------------------------------------------
    print("\n=== Eksperimen 3: Exploration Ablation (DQN) ===")
    dqn_eps001 = train_and_time(DQN, "dqn_eps001", exploration_final_eps=0.01)
    dqn_eps01 = train_and_time(DQN, "dqn_eps01", exploration_final_eps=0.1)

    eps001_mean, eps001_std = evaluate(dqn_eps001)
    eps01_mean, eps01_std = evaluate(dqn_eps01)
    print("\n=== Hasil Evaluasi Eksperimen 3 (10 Episodes) ===")
    print(f"eps_end=0.01 (mostly greedy)   : {eps001_mean:.1f} +/- {eps001_std:.1f}")
    print(f"eps_end=0.10 (more exploration): {eps01_mean:.1f} +/- {eps01_std:.1f}")

    x_eps001, y_eps001 = smoothed_rewards("dqn_eps001.monitor.csv")
    x_eps01, y_eps01 = smoothed_rewards("dqn_eps01.monitor.csv")

    if x_eps001.size > 0 and x_eps01.size > 0:
        plt.figure(figsize=(10, 5))
        plt.plot(x_eps001, y_eps001, label="eps_end=0.01 (mostly greedy)", color="#8e44ad")
        plt.plot(x_eps01, y_eps01, label="eps_end=0.10 (more exploration)", color="#16a085")
        plt.xlabel("Timesteps")
        plt.ylabel("Episode Reward (smoothed)")
        plt.title("DQN Exploration Ablation on CartPole-v1")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig("epsilon_ablation.png", dpi=150)
        plt.close()
        print("Grafik Tersimpan: epsilon_ablation.png")


if __name__ == "__main__":
    main()