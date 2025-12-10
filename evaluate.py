import os
import time
import torch
import glob
import numpy as np
from Train_Robot6 import GaussianPolicy
from Robot6_SAC import Robot6SacEnv

# Cấu hình tần số
CONTROL_FREQ = 100.0  # 100Hz
FRAME_TIME = 1.0 / CONTROL_FREQ

def get_default_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def load_checkpoint(ckpt_path, obs_dim, act_dim, device):
    """Tự động tìm file .pth nếu không chỉ định đường dẫn"""
    ckpt_path = '.\\latest.pth'
    
    print(f"-> Đang tải model: {ckpt_path}")
    
    policy = GaussianPolicy(obs_dim, act_dim).to(device)
    # Thêm weights_only=False để cho phép load các biến Numpy
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    
    # Xử lý các định dạng lưu dict khác nhau
    if 'policy_state' in ckpt:
        policy.load_state_dict(ckpt['policy_state'])
    elif 'policy' in ckpt:
        policy.load_state_dict(ckpt['policy'])
    else:
        # Trường hợp lưu trực tiếp state_dict
        policy.load_state_dict(ckpt)
        
    policy.eval()
    return policy

def run_evaluation(num_episodes=10, ckpt_path=None):
    # 1. Khởi tạo môi trường với GUI và Realtime
    env = Robot6SacEnv(use_gui=True, use_real_time=True)
    
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]
    device = get_default_device()

    # 2. Tải Policy
    policy = load_checkpoint(ckpt_path, obs_dim, act_dim, device)

    print(f"\nBắt đầu chạy thử nghiệm {num_episodes} tập với tần số {CONTROL_FREQ}Hz...")
    
    for ep in range(num_episodes):
        obs, _ = env.reset()
        done = False
        ep_reward = 0.0
        step_count = 0

        while True:
            iter_start = time.time()

            # Chuyển obs sang tensor
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(device)

            # Lấy hành động từ mạng (dùng mean để hành động mượt mà nhất khi test)
            with torch.no_grad():
                mu, _ = policy.forward(obs_tensor)
                action = torch.tanh(mu).cpu().numpy()[0]

            print(action)
            theta_dot_1, theta_dot_2, theta_dot_3, theta_dot_4, theta_dot_5, theta_dot_6, alpha = action
            if alpha < 0.2:
                alpha = 0.0

            action = np.array([1.2*theta_dot_1, 1/2*theta_dot_2, 1/2*theta_dot_3, theta_dot_4, 0, 0, alpha])
            # Thực thi hành động
            obs, reward, done, truncated, _ = env.step(action)
            
            # Nếu môi trường trả về truncated (hết thời gian), coi như xong
            if truncated:
                done = True

            ep_reward += reward
            step_count += 1

            # --- Logic giữ tần số 100Hz ---
            iter_end = time.time()
            elapsed = iter_end - iter_start
            sleep_time = FRAME_TIME - elapsed
            
            if sleep_time > 0:
                time.sleep(sleep_time)
            # ------------------------------

        print(f"Episode {ep+1}: Reward = {ep_reward:.2f} | Steps = {step_count}")

    env.close()
    print("Hoàn tất.")

if __name__ == '__main__':
    # Bạn có thể đổi đường dẫn file .pth trực tiếp ở đây hoặc để None để tự tìm
    MY_CHECKPOINT = None 
    # Ví dụ: MY_CHECKPOINT = "checkpoints/run_1/best.pth"
    
    run_evaluation(num_episodes=1000, ckpt_path=MY_CHECKPOINT)