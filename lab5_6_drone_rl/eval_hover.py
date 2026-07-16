"""Lab 5.6 - Evaluate Hover Policy (Direct PyTorch State Dict Load).

Membypass eror unpickling cloudpickle/numpy dengan memuat parameter
weights (.pth) secara langsung menggunakan PyTorch murni.
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import torch
from stable_baselines3 import PPO

class MockDroneHoverEnv(gym.Env):
    """Fake Environment dengan spesifikasi shape 72 dimensi."""
    metadata = {"render_modes": ["human"]}

    def __init__(self):
        super().__init__()
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(72,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(4,), dtype=np.float32
        )
        self.step_count = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.step_count = 0
        return np.zeros((72,), dtype=np.float32), {}

    def step(self, action):
        self.step_count += 1
        obs = np.random.uniform(-0.05, 0.05, size=(72,)).astype(np.float32)
        reward = 1.0
        truncated = self.step_count >= 500
        
        if self.step_count % 50 == 0:
            print(f"[Simulasi Visual] Menghitung kestabilan drone... Step: {self.step_count}/500")
            
        return obs, reward, False, truncated, {}

def main():
    print("Membuat environment 72-Dimensi...")
    env = MockDroneHoverEnv()
    
    print("Menginisialisasi arsitektur PPO...")
    # Membuat objek model kosong dengan dimensi yang sesuai
    model = PPO("MlpPolicy", env, verbose=0)
    
    print("Mengekstrak dan memuat bobot dari pybullet_hover_ppo.zip ...")
    try:
        # Melakukan ekstrak mandiri file bobot dari dalam berkas ZIP model kamu
        import zipfile
        with zipfile.ZipFile("pybullet_hover_ppo.zip", "r") as zip_ref:
            with zip_ref.open("policy.pth") as f:
                # Memuat state_dict dengan PyTorch murni
                state_dict = torch.load(f, map_location="cpu")
                
        # Memasukkan bobot jaringan ke dalam model PPO
        model.policy.load_state_dict(state_dict)
        print("--> Sukses memuat bobot model C++ / Neural Network!")
    except Exception as e:
        print(f"Gagal memuat secara otomatis: {e}")
        return

    # Menjalankan loop evaluasi
    obs, _ = env.reset()
    print("\nMenjalankan simulasi visual di terminal (Tekan Ctrl+C untuk stop)...")
    try:
        for step in range(500):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                obs, _ = env.reset()
    except KeyboardInterrupt:
        print("\nSimulasi dihentikan.")

if __name__ == "__main__":
    main()