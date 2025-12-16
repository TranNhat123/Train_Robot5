# evaluate_robot5.py
import os
import time
import argparse
import torch
import numpy as np
import cvxpy as cp

from Train_Robot5 import GaussianPolicy, find_latest_checkpoint
from Robot5_SAC import Robot5SacEnv

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def solve_cbf_qp(u_nom, d_min_ext, d_coll_ext, jac_ext, d_min_self, d_coll_self, jac_self, gamma=5.0):
    """
    Giải bài toán Quadratic Program (QP) của CBF để tìm hành động an toàn.

    Args:
        u_nom (np.array): Hành động danh nghĩa (nominal action) từ policy RL.
        d_min_ext (float): Khoảng cách tối thiểu tới vật cản bên ngoài.
        d_coll_ext (float): Ngưỡng va chạm với vật cản bên ngoài.
        jac_ext (np.array): Jacobian của d_min_ext theo các góc khớp.
        d_min_self (float): Khoảng cách tự va chạm tối thiểu.
        d_coll_self (float): Ngưỡng tự va chạm.
        jac_self (np.array): Jacobian của d_min_self theo các góc khớp.
        gamma (float): Hệ số của CBF.

    Returns:
        np.array: Hành động an toàn (safe action) sau khi điều chỉnh.
    """
    act_dim = len(u_nom)
    u = cp.Variable(act_dim)
    
    # Mục tiêu: tìm u gần nhất với u_nom
    objective = cp.Minimize(cp.sum_squares(u - u_nom))
    
    constraints = []
    
    # Ràng buộc 1: An toàn với vật cản bên ngoài
    # h_ext = d_min_ext - d_coll_ext
    # Điều kiện CBF: jac_ext @ u >= -gamma * h_ext
    if jac_ext is not None and d_min_ext < float('inf'):
        h_ext = d_min_ext - d_coll_ext
        # Chỉ áp dụng CBF khi ở gần vùng nguy hiểm để tránh can thiệp không cần thiết
        if h_ext < 2.0 * d_coll_ext: # Vùng ảnh hưởng của CBF
            constraints.append(jac_ext @ u >= -gamma * h_ext)
            # print(f"[CBF-Ext] Active: h={h_ext:.3f}")

    # Ràng buộc 2: An toàn tự va chạm
    # h_self = d_min_self - d_coll_self
    # Điều kiện CBF: jac_self @ u >= -gamma * h_self
    if jac_self is not None and d_min_self < float('inf'):
        h_self = d_min_self - d_coll_self
        if h_self < 2.0 * d_coll_self: # Vùng ảnh hưởng của CBF
            constraints.append(jac_self @ u >= -gamma * h_self)
            # print(f"[CBF-Self] Active: h={h_self:.3f}")

    # Ràng buộc về giới hạn vận tốc (giữ nguyên như trong môi trường)
    constraints.append(u >= -1.0)
    constraints.append(u <= 1.0)

    # Nếu không có ràng buộc CBF nào được kích hoạt, trả về hành động ban đầu
    if len(constraints) <= 2: # Chỉ có ràng buộc vận tốc
        return np.clip(u_nom, -1.0, 1.0)

    # Giải bài toán QP
    problem = cp.Problem(objective, constraints)
    try:
        # Sử dụng solver OSQP, phù hợp cho các bài toán QP trong robotics
        problem.solve(solver=cp.OSQP, warm_start=True, verbose=False)
    except cp.error.SolverError:
        print("[Warning] CBF-QP solver failed. Using clipped nominal action.")
        return np.clip(u_nom, -1.0, 1.0)

    if u.value is not None:
        return u.value
    else:
        # Nếu không tìm được lời giải, trả về hành động ban đầu đã được clip
        # Điều này có thể xảy ra nếu các ràng buộc mâu thuẫn
        print("[Warning] CBF-QP infeasible. Using clipped nominal action.")
        return np.clip(u_nom, -1.0, 1.0)

def evaluate_with_cbf(args):
    # --- 1. Khởi tạo môi trường ---
    # Bật GUI để quan sát, không dùng real-time để chạy nhanh hơn
    env = Robot5SacEnv(use_gui=True, use_real_time=True, gui_draw_interval=10)
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]

    # --- 2. Tải policy đã huấn luyện ---
    policy = GaussianPolicy(obs_dim, act_dim).to(device)
    
    ckpt_path = "latest.pth"
    if not ckpt_path or not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found at '{ckpt_path}'. Please specify a valid path with --ckpt.")
    
    print(f"Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    policy.load_state_dict(ckpt['policy'])
    policy.eval() # Chuyển sang chế độ đánh giá

    # --- 3. Vòng lặp đánh giá ---
    num_episodes = args.num_episodes
    for ep in range(num_episodes):
        s, info = env.reset()
        done, truncated = False, False
        ep_reward = 0
        steps = 0
        
        print(f"\n--- Episode {ep+1}/{num_episodes} ---")

        while not (done or truncated):
            # --- Lấy hành động từ policy (u_nom) ---
            with torch.no_grad():
                s_t = torch.FloatTensor(s).unsqueeze(0).to(device)
                # Sử dụng mu (mean) của distribition làm hành động, không cần sample ngẫu nhiên
                mu, _ = policy.forward(s_t)
                u_nom_t = torch.tanh(mu) # Áp dụng tanh như lúc training
                u_nom = u_nom_t.cpu().numpy().flatten()

            # --- Áp dụng CBF để đảm bảo an toàn ---
            if args.use_cbf:
                # Lấy thông tin cần thiết từ môi trường
                d_min_ext = info.get('d_min_external', float('inf'))
                jac_ext = info.get('jacobian_external')
                d_min_self = info.get('d_min_self', float('inf'))
                jac_self = info.get('jacobian_self')
                
                d_coll_ext = env.d_coll + 0.005 # Thêm một khoảng an toàn nhỏ cho va chạm với vật cản bên ngoài
                d_self_coll = env.d_self_coll + 0.005 # Thêm một khoảng an toàn nhỏ cho tự va chạm

                # Giải QP để tìm hành động an toàn
                u_safe = solve_cbf_qp(u_nom, d_min_ext, d_coll_ext, jac_ext, d_min_self, d_self_coll, jac_self, gamma=args.cbf_gamma)
                action_to_take = u_safe
            else:
                action_to_take = u_nom

            # --- Thực thi hành động trong môi trường ---
            s, r, done, truncated, info = env.step(action_to_take)
            ep_reward += r
            steps += 1

            # In thông tin khoảng cách để theo dõi
            d_ext = info.get('d_min_external', float('inf'))
            d_self = info.get('d_min_self', float('inf'))
            print(f"\rStep {steps}: d_ext={d_ext:.3f} (coll={env.d_coll}), d_self={d_self:.3f} (coll={env.d_self_coll})", end="")

            time.sleep(0.01) # Chậm lại để dễ quan sát

        print(f"\nEpisode finished. Total steps: {steps}, Total reward: {ep_reward:.2f}")

    env.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a trained SAC agent for Robot5 with optional CBF.")
    parser.add_argument("--ckpt", type=str, default="", help="Path to the checkpoint file (.pth) to load. If empty, loads the latest one.")
    parser.add_argument("--num-episodes", type=int, default=10, help="Number of episodes to run for evaluation.")
    parser.add_argument("--use-cbf", action="store_true", help="Enable Control Barrier Function for safety.")
    parser.add_argument("--cbf-gamma", type=float, default=5.0, help="Gamma parameter for the CBF controller.")
    
    args = parser.parse_args()
    evaluate_with_cbf(args)