import os
import time
import torch
import glob
import pybullet as p
import numpy as np
from Train_Robot5 import GaussianPolicy
from Robot5_SAC import Robot5SacEnv

# Cấu hình tần số
CONTROL_FREQ = 100.0  # 100Hz
FRAME_TIME = 1.0 / CONTROL_FREQ

def get_default_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def load_checkpoint(ckpt_path, obs_dim, act_dim, device):
    """Tự động tìm file .pth nếu không chỉ định đường dẫn"""
    # Nếu không có đường dẫn, tự động tìm checkpoint mới nhất
    if ckpt_path is None or not os.path.isfile(ckpt_path):
        candidates = glob.glob("checkpoints/*/latest.pth")
        if candidates:
            ckpt_path = max(candidates, key=os.path.getmtime)
            print(f"-> Không tìm thấy checkpoint chỉ định, sử dụng mới nhất: {ckpt_path}")
        else:
            raise FileNotFoundError("Không tìm thấy checkpoint nào trong thư mục checkpoints/")
    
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

def run_evaluation(num_episodes=10, ckpt_path=None, record_path=None, max_runtime_seconds=None):
    # 1. Khởi tạo môi trường với GUI
    env = Robot5SacEnv(use_gui=True)

    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]
    device = get_default_device()

    # 2. Tải Policy
    policy = load_checkpoint(ckpt_path, obs_dim, act_dim, device)

    # --- Bắt đầu ghi video và xử lý an toàn ---
    log_id = -1
    if record_path:
        os.makedirs(os.path.dirname(record_path), exist_ok=True)
        log_id = p.startStateLogging(p.STATE_LOGGING_VIDEO_MP4, record_path)
        print(f"-> Đang ghi video vào: {record_path}")

    try:
        print(f"\nBắt đầu chạy thử nghiệm với tần số {CONTROL_FREQ}Hz...")
        print("Nhấn Ctrl+C để dừng và lưu video bất cứ lúc nào.")
        
        start_time = time.time()

        for ep in range(num_episodes):
            obs, _ = env.reset()
            done = False
            ep_reward = 0.0
            step_count = 0

            while not done:
                # Kiểm tra thời gian chạy tối đa
                if max_runtime_seconds and (time.time() - start_time > max_runtime_seconds):
                    print(f"\nĐã đạt thời gian chạy tối đa ({max_runtime_seconds}s). Dừng lại...")
                    # Đặt done=True để thoát cả 2 vòng lặp
                    done = True
                    # Gán ep = num_episodes để thoát vòng lặp for bên ngoài
                    ep = num_episodes 
                    break

                iter_start = time.time()

                # Chuyển obs sang tensor
                obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(device)

                # Lấy hành động từ mạng (dùng mean để hành động mượt mà nhất khi test)
                with torch.no_grad():
                    mu, _ = policy.forward(obs_tensor)
                    action = torch.tanh(mu).cpu().numpy()[0]

                # Thực thi hành động
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated

                ep_reward += reward
                step_count += 1

                # --- Logic giữ tần số 100Hz ---
                iter_end = time.time()
                elapsed = iter_end - iter_start
                sleep_time = FRAME_TIME - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)
                # ------------------------------

            if ep < num_episodes: # Chỉ in nếu không bị break bởi max_runtime
                print(f"Episode {ep+1}: Reward = {ep_reward:.2f} | Steps = {step_count}")

    except KeyboardInterrupt:
        print("\n[INFO] Đã nhận tín hiệu Ctrl+C. Dừng và lưu video...")
    finally:
        # Khối này LUÔN LUÔN được chạy, dù chương trình kết thúc bình thường hay bị ngắt
        if log_id != -1:
            p.stopStateLogging(log_id)
            print(f"[INFO] Video đã được lưu thành công.")
        env.close()
        print("[INFO] Hoàn tất.")

if __name__ == '__main__':
    # Bạn có thể đổi đường dẫn file .pth trực tiếp ở đây hoặc để None để tự tìm
    MY_CHECKPOINT = None 
    # Ví dụ: MY_CHECKPOINT = "checkpoints/run_1/best.pth"
    
    # --- CẤU HÌNH GHI VIDEO ---
    # Đặt đường dẫn để lưu video. Để None nếu không muốn ghi.
    RECORD_VIDEO_PATH = "videos/evaluation_full_run.mp4"

    # Đặt thời gian chạy tối đa (giây). Để None để chạy vô hạn (hoặc cho đến khi hết episodes).
    # Ví dụ: 60 giây để "lưu theo phút"
    MAX_RUNTIME_SECONDS = 60 

    run_evaluation(num_episodes=1000, ckpt_path=MY_CHECKPOINT, record_path=RECORD_VIDEO_PATH, max_runtime_seconds=MAX_RUNTIME_SECONDS)