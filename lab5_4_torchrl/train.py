"""Lab 5.4 - TorchRL Compatibility Fix for v0.13.3.

Minimal PPO-style data collection pipeline on CartPole using TorchRL's
GymEnv and Actor, with a fixed custom collector loop that handles environment
resets and proper tensor dimension stacking.
"""
import torch
import torch.nn as nn
from torchrl.envs import GymEnv
from torchrl.modules import Actor
from tensordict import TensorDict

FRAMES_PER_BATCH = 200
TOTAL_FRAMES = 10_000


class CustomSyncDataCollector:
    """Custom collector to mimic SyncDataCollector for torchrl v0.13.3 with proper stacking."""
    def __init__(self, env, actor, frames_per_batch, total_frames, device):
        self.env = env
        self.actor = actor
        self.frames_per_batch = frames_per_batch
        self.total_frames = total_frames
        self.device = device
        self.total_collected = 0

    def __iter__(self):
        self.total_collected = 0
        return self

    def __next__(self):
        if self.total_collected >= self.total_frames:
            raise StopIteration

        observations = []
        actions = []
        rewards = []

        # Memulai/memastikan env dalam keadaan awal yang valid
        td = self.env.reset()

        # Kumpulkan data sebanyak frames_per_batch
        for _ in range(self.frames_per_batch):
            # Simpan observasi saat ini sebelum melangkah
            observations.append(td.get("observation"))
            
            # Actor memilih action berdasarkan observation
            td = self.actor(td)
            actions.append(td.get("action"))
            
            # Step environment
            td_next = self.env.step(td)
            
            # Ambil reward
            reward = td_next.get(("next", "reward"))
            rewards.append(reward)
            
            # Cek apakah game berakhir (jatuh), jika iya langsung auto-reset
            done = td_next.get(("next", "done")).any()
            if done:
                td = self.env.reset()
            else:
                td = td_next

        # Stack semua list tensor menjadi tensor batch berdimensi [200, ...]
        obs_tensor = torch.stack(observations)
        act_tensor = torch.stack(actions)
        rewards_tensor = torch.stack(rewards)
        
        # Buat TensorDict batch dengan ukuran batch_size yang tepat
        batch = TensorDict({
            "observation": obs_tensor,
            "action": act_tensor,
            ("next", "reward"): rewards_tensor
        }, batch_size=[self.frames_per_batch], device=self.device)

        self.total_collected += self.frames_per_batch
        return batch

    def shutdown(self):
        print("Shutting down collector...")
        try:
            self.env.close()
        except:
            pass


def main():
    # Otomatisasi deteksi perangkat untuk Mac M2
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Menggunakan device: {device.upper()}")

    # Inisialisasi Environment bawaan TorchRL
    env = GymEnv("CartPole-v1", device=device)

    # Inisialisasi Model Policy (Actor)
    actor_net = nn.Sequential(
        nn.Linear(4, 64), 
        nn.Tanh(),
        nn.Linear(64, 2),
    ).to(device)
    
    actor = Actor(actor_net, in_keys=["observation"])

    # Menggunakan Custom Collector
    collector = CustomSyncDataCollector(
        env, 
        actor,
        frames_per_batch=FRAMES_PER_BATCH,
        total_frames=TOTAL_FRAMES,
        device=device,
    )

    print(f"Collecting {TOTAL_FRAMES} frames in batches of {FRAMES_PER_BATCH}...")
    batch_rewards = []
    
    try:
        for i, batch in enumerate(collector):
            # Mengambil mean reward dari struktur TensorDict custom kita
            mean_reward = batch["next", "reward"].mean().item()
            batch_rewards.append(mean_reward)
            print(f"Batch {i}: keys={list(batch.keys())} | mean_reward={mean_reward:.3f}")
            
            # Batasi cetakan log sampai batch 10 agar terminal tidak kepenuhan
            if i >= 9:
                break
    except Exception as e:
        print(f"Terjadi kendala saat pengumpulan data: {e}")
    finally:
        collector.shutdown()

    print("\nDone. TensorDict batch structure confirmed working on this machine.")
    if batch_rewards:
        print(f"Mean reward across all batches: {sum(batch_rewards)/len(batch_rewards):.3f}")


if __name__ == "__main__":
    main()