# Train_Robot5.py
import os, time, csv, glob, argparse, random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from collections import deque
from torch.utils.tensorboard import SummaryWriter
from Robot5_SAC import Robot5SacEnv

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def find_latest_checkpoint(checkpoint_dir="checkpoints"):
    if not os.path.isdir(checkpoint_dir): return None
    latest_candidates = glob.glob(os.path.join(checkpoint_dir, "*/latest.pth"))
    if latest_candidates: return max(latest_candidates, key=os.path.getmtime)
    all_candidates = glob.glob(os.path.join(checkpoint_dir, "*/ckpt_ep_*.pth"))
    if all_candidates: return max(all_candidates, key=os.path.getmtime)
    return None

class MLP(nn.Module):
    def __init__(self, in_dim, out_dim, hidden_dim=512):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, hidden_dim)
        self.fc5 = nn.Linear(hidden_dim, hidden_dim) # Thêm lớp ẩn thứ 5
        self.fc6 = nn.Linear(hidden_dim, out_dim)   # Lớp output
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = F.relu(self.fc4(x))
        x = F.relu(self.fc5(x)) # Thêm forward pass cho lớp mới
        return self.fc6(x)

class GaussianPolicy(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden_dim=512, log_std_min=-6, log_std_max=3.0):
        super().__init__()
        self.net = MLP(obs_dim, 2 * act_dim, hidden_dim)
        self.log_std_min = log_std_min
        # allow a larger upper bound on log-std to enable wider action distributions for exploration
        self.log_std_max = log_std_max

    def forward(self, obs):
        mu_logstd = self.net(obs)
        mu, log_std = torch.chunk(mu_logstd, 2, dim=-1)
        log_std = torch.clamp(log_std, self.log_std_min, self.log_std_max)
        std = torch.exp(log_std)
        return mu, std

    def sample(self, obs):
        mu, std = self.forward(obs)
        normal = torch.distributions.Normal(mu, std)
        x_t = normal.rsample()
        
        # --- QUAN TRỌNG: Dùng Tanh cho TOÀN BỘ output (cả Velocity và Alpha) ---
        action = torch.tanh(x_t)
        
        # Log prob correction chuẩn cho Tanh
        log_prob = normal.log_prob(x_t)
        log_prob -= torch.log(1 - action.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        return action, log_prob

class ReplayBuffer:
    def __init__(self, capacity=1_000_000):
        self.buffer = deque(maxlen=capacity)
    def push(self, s, a, r, s2, d):
        self.buffer.append((s, a, r, s2, d))
    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        s, a, r, s2, d = map(np.array, zip(*batch))
        return (torch.FloatTensor(s).to(device), torch.FloatTensor(a).to(device),
                torch.FloatTensor(r).unsqueeze(-1).to(device), torch.FloatTensor(s2).to(device),
                torch.FloatTensor(d).unsqueeze(-1).to(device))
    def __len__(self): return len(self.buffer)

def train_sac(args):
    env = Robot5SacEnv(use_gui=True, use_real_time=False,
                       throttle_gui=args.throttle_gui, gui_draw_interval=args.gui_draw_interval)
    obs_dim = env.observation_space.shape[0] # 69
    act_dim = env.action_space.shape[0]      # 6
    print(f"Obs Dim: {obs_dim}, Act Dim: {act_dim}")

    policy = GaussianPolicy(obs_dim, act_dim).to(device)
    q1 = MLP(obs_dim + act_dim, 1).to(device)
    q2 = MLP(obs_dim + act_dim, 1).to(device)
    q1_target = MLP(obs_dim + act_dim, 1).to(device); q1_target.load_state_dict(q1.state_dict())
    q2_target = MLP(obs_dim + act_dim, 1).to(device); q2_target.load_state_dict(q2.state_dict())

    # Lower policy LR slightly when increasing model capacity
    policy_opt = optim.Adam(policy.parameters(), lr=1e-4)
    # Use a smaller LR for critics to stabilize large TD updates
    q_opt = optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=1e-4)
    
    # --- Cải thiện khám phá ---
    # 1. Giảm learning rate của alpha để nó hội tụ chậm hơn.
    # 2. Đặt target_entropy âm hơn để khuyến khích entropy (khám phá) cao hơn.
    # Khởi tạo log_alpha với giá trị lớn hơn để tăng nhiệt độ ban đầu, thúc đẩy khám phá mạnh mẽ.
    # alpha ban đầu sẽ là exp(2.0) ~= e^2, khiến policy ban đầu gần như ngẫu nhiên hoàn toàn.
    log_alpha = torch.tensor([2.0], requires_grad=True, device=device)
    # Increase alpha LR so temperature adapts faster to reach the (more negative) target entropy
    alpha_opt = optim.Adam([log_alpha], lr=1e-5) # TĂNG LR LÊN 1e-5 
    # Make target_entropy more negative to encourage higher policy entropy (more exploration)
    target_entropy = -act_dim * 3 # e.g., -24 for 6-dim action space

    buffer = ReplayBuffer()
    batch_size, gamma, tau = 1024, 0.99, 0.005
    # Reward scaling: divide environment reward by this factor before storing
    # and using in TD-targets to reduce magnitude of Q-targets.
    # Updated default after switching to penalty-style rewards.
    reward_scale = float(os.environ.get("REWARD_SCALE", "20.0"))
    total_steps = 10_000_000 # Total steps for the entire training run
    start_steps = 50000  # Increased to 50k steps of random exploration before training
    
    checkpoint_dir = "checkpoints"
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    global_step = 0
    start_episode = 0
    best_reward = -float("inf")
    
    if args.resume:
        resume_ckpt = args.resume_ckpt if args.resume_ckpt else find_latest_checkpoint(checkpoint_dir)
        if resume_ckpt and os.path.isfile(resume_ckpt):
            print(f"[RESUME] Loading: {resume_ckpt}")
            ckpt = None
            try:
                ckpt = torch.load(resume_ckpt, map_location=device, weights_only=False)
            except Exception as e2:
                print(f"[RESUME] Failed to load checkpoint: {e2}")
            
            if ckpt is not None:
                policy.load_state_dict(ckpt["policy"])
                q1.load_state_dict(ckpt["q1"])
                q2.load_state_dict(ckpt["q2"])
                q1_target.load_state_dict(ckpt["q1_target"])
                q2_target.load_state_dict(ckpt["q2_target"])
                policy_opt.load_state_dict(ckpt["policy_opt"])
                q_opt.load_state_dict(ckpt["q_opt"])
                global_step = ckpt.get("global_step", 0)
                start_episode = ckpt.get("episode", 0) + 1
                best_reward = ckpt.get("best_reward", -float("inf"))
                print(f"[RESUME] Checkpoint loaded successfully at episode {start_episode}")

                # Logic để reset temperature khi resume
                if args.reset_temp_on_resume:
                    print("  [INFO] --reset-temp-on-resume: Temperature has been reset to its initial value for re-exploration.")
                    # Reset lại log_alpha và optimizer của nó về giá trị ban đầu một cách tường minh
                    log_alpha = torch.tensor([2.0], requires_grad=True, device=device)
                    alpha_opt = optim.Adam([log_alpha], lr=1e-5)
                else:
                    # Load temperature từ checkpoint nếu không reset
                    alpha_opt.load_state_dict(ckpt["alpha_opt"])
                    log_alpha.data = ckpt["log_alpha"].to(device)
                    print(f"  [INFO] Resumed temperature from checkpoint. log_alpha: {log_alpha.item():.4f}")
    
    run_name = os.path.basename(os.path.dirname(resume_ckpt)) if (args.resume and resume_ckpt) else f"sac_{time.strftime('%Y%m%d-%H%M%S')}"
    log_dir = os.path.join("runs", run_name)
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=log_dir)
    csv_path = os.path.join(log_dir, "training.csv")
    if not os.path.exists(csv_path):
        with open(csv_path, "w", newline="") as f:
            csv.writer(f).writerow([
                "episode",
                "global_step",
                "episode_reward",
                "avg_reward_per_step",
                "episode_length",
                "R1_avg",
                "R_self_avg",
                "R3_avg",
                "R4_avg",
                "external_collisions",
                "self_collisions",
                "collisions",
                # Per-episode averaged training metrics
                "Q1_loss_avg",
                "Q2_loss_avg",
                "Policy_loss_avg",
                "Alpha_loss_avg",
                "Q_new_mean_avg",
                "Q_target_mean_avg",
                "GradNorm_Critic_avg",
                "GradNorm_Policy_avg",
                "ReplaySize_avg",
                "updates_count",
            ])
    
    # --- MODIFIED: Run for a total number of steps in one continuous session ---
    s, _ = env.reset() # Reset environment only once at the beginning
    for ep in range(start_episode, 10000): # Outer loop for logging and saving checkpoints
        ep_reward = 0
        ep_alpha_val = 0
        steps_in_ep = 0
        ep_R1_list = []
        ep_R_self_list = []
        ep_R3_list = []
        ep_R4_list = []
        ep_ext_collisions = 0
        ep_self_collisions = 0
        ep_collisions = 0
        # Per-episode accumulators for training metrics (averaged later)
        updates_count = 0
        sum_q1_loss = 0.0
        sum_q2_loss = 0.0
        sum_policy_loss = 0.0
        sum_alpha_loss = 0.0
        sum_q_new_mean = 0.0
        sum_q_target_mean = 0.0
        sum_gradnorm_critic = 0.0
        sum_gradnorm_policy = 0.0
        sum_replay_size = 0.0

        # Inner loop runs for a fixed number of steps to define a logging "episode"
        # The environment state is NOT reset between these episodes.
        for _ in range(env.max_steps):
            global_step += 1
            steps_in_ep += 1
            
            if global_step < start_steps:
                # Random [-1, 1] cho tất cả 7 chiều (khớp với Tanh output)
                a = np.random.uniform(-1, 1, act_dim)
            else:
                with torch.no_grad():
                    s_t = torch.FloatTensor(s).unsqueeze(0).to(device)
                    a_t, _ = policy.sample(s_t)
                    a = a_t.cpu().numpy()[0]

            s2, r, done, truncated, info = env.step(a) # `done` is True on collision

            # --- MODIFIED: Print reward and distances at each step ---
            d_ext = info.get('d_min_external', float('inf'))
            d_self = info.get('d_min_self', float('inf'))
            print(f"\rStep {global_step}: Reward={r:.2f}, d_ext={d_ext:.3f}, d_self={d_self:.3f}", end="")

            # --- MODIFIED: Randomize goal when the current one is reached ---
            if info.get('reached_goal', False):
                print(f"\nGoal reached at step {global_step}! Setting new random goal.")
                new_goal = np.array([np.random.uniform(-0.3, 0.3), np.random.uniform(-0.2, -0.4), np.random.uniform(0.25, 0.45)])
                env.set_target_robot5(*new_goal)
                env.goal_robot5 = new_goal

            # store a scaled reward to keep TD-targets small (helps avoid huge Q-loss)
            r_scaled = float(r) / reward_scale
            buffer.push(s, a, r_scaled, s2, float(done))
            s = s2
            ep_reward += r
            ep_alpha_val += info.get('alpha', 0.0)
            if 'R1' in info: ep_R1_list.append(info['R1'])
            if 'R_self' in info: ep_R_self_list.append(info['R_self'])
            if 'R3' in info: ep_R3_list.append(info['R3'])
            if 'R4' in info: ep_R4_list.append(info['R4'])
            # Count external and self collisions separately when info provides them
            try:
                if info.get('d_min_external', float('inf')) < getattr(env, 'd_coll', float('inf')):
                    ep_ext_collisions += 1
            except Exception:
                pass
            try:
                if info.get('d_min_self', float('inf')) < getattr(env, 'd_self_coll', float('inf')):
                    ep_self_collisions += 1
            except Exception:
                pass
            ep_collisions = ep_ext_collisions + ep_self_collisions

            if len(buffer) > batch_size and global_step >= start_steps:
                sb, ab, rb, s2b, db = buffer.sample(batch_size)
                
                with torch.no_grad():
                    a2, log_pi2 = policy.sample(s2b)
                    q_next = torch.min(q1_target(torch.cat([s2b, a2], 1)), q2_target(torch.cat([s2b, a2], 1)))
                    alpha_sac = log_alpha.exp()
                    y = rb + gamma * (1 - db) * (q_next - alpha_sac * log_pi2)

                # Critic losses separately (for logging) -- use Huber loss to be robust
                q1_loss = F.smooth_l1_loss(q1(torch.cat([sb, ab], 1)), y)
                q2_loss = F.smooth_l1_loss(q2(torch.cat([sb, ab], 1)), y)
                # --- 1. CRITIC UPDATE ---
                q_loss = q1_loss + q2_loss

                q_opt.zero_grad()
                q_loss.backward()

                # Clip grads for critic networks to avoid explosion
                q_grad_norm = torch.nn.utils.clip_grad_norm_(list(q1.parameters()) + list(q2.parameters()), max_norm=1.0)

                q_opt.step()

                # --- 2. POLICY UPDATE ---
                a_new, log_pi_new = policy.sample(sb)
                q_new = torch.min(q1(torch.cat([sb, a_new], 1)), q2(torch.cat([sb, a_new], 1)))
                alpha_sac = log_alpha.exp()
                policy_loss = (alpha_sac * log_pi_new - q_new).mean()

                policy_opt.zero_grad()
                policy_loss.backward()
                
                # [SỬA LẠI] Tương tự cho Policy
                policy_grad_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=1.0)
                
                policy_opt.step()

                # --- 3. ALPHA UPDATE ---
                # (Giữ nguyên vì Alpha ít khi bị bùng nổ, nhưng nếu muốn chắc chắn cũng có thể clip)
                # Allow alpha to be learned from the beginning. The high initial value already encourages exploration.
                # Delaying the update can make critic learning unstable.
                alpha_loss = -(log_alpha * (log_pi_new + target_entropy).detach()).mean()
                alpha_opt.zero_grad()
                alpha_loss.backward()
                alpha_opt.step()
                # Soft update targets
                for p, tp in zip(q1.parameters(), q1_target.parameters()): tp.data.mul_(1-tau).add_(tau*p.data)
                for p, tp in zip(q2.parameters(), q2_target.parameters()): tp.data.mul_(1-tau).add_(tau*p.data)

                # ===== LOG METRICS (per step for monitoring) =====
                writer.add_scalar("Loss/Q1", q1_loss.item(), global_step)
                writer.add_scalar("Loss/Q2", q2_loss.item(), global_step)
                writer.add_scalar("Loss/Policy", policy_loss.item(), global_step)
                writer.add_scalar("Loss/Alpha", alpha_loss.item(), global_step)
                
                # --- Ghi log các thành phần reward đã nhân hệ số ---
                r1_weighted = env.k1 * info.get('R1', 0.0)
                r_self_weighted = env.k_self * info.get('R_self', 0.0)
                r3_weighted = env.k3 * info.get('R3', 0.0)
                r4_weighted = env.k_switch * info.get('R4', 0.0)
                base_reward = r1_weighted + r_self_weighted + r3_weighted + r4_weighted

                writer.add_scalar("Reward_Weighted/R1_weighted_step", r1_weighted, global_step)
                writer.add_scalar("Reward_Weighted/R_self_weighted_step", r_self_weighted, global_step)
                writer.add_scalar("Reward_Weighted/R3_weighted_step", r3_weighted, global_step)
                writer.add_scalar("Reward_Weighted/R4_weighted_step", r4_weighted, global_step)
                writer.add_scalar("Reward_Weighted/Base_Reward_step", base_reward, global_step)
                writer.add_scalar("Reward/Total_unscaled_step", r, global_step)

                # --- Ghi log tỷ lệ % của từng thành phần reward ---
                # (chỉ tính khi base_reward khác 0 để tránh lỗi chia cho 0)
                if abs(base_reward) > 1e-6:
                    reward_percentages = {
                        'R1_percent': (r1_weighted / base_reward) * 100,
                        'R_self_percent': (r_self_weighted / base_reward) * 100,
                        'R3_percent': (r3_weighted / base_reward) * 100,
                        'R4_percent': (r4_weighted / base_reward) * 100,
                    }
                    writer.add_scalars("Reward_Percent/Components", reward_percentages, global_step)

                writer.add_scalar("Metrics/Temperature", alpha_sac.item(), global_step)
                writer.add_scalar("Metrics/LogAlpha", log_alpha.item(), global_step)
                # Log pi stats
                try:
                    writer.add_scalar("Metrics/LogPi_Mean", log_pi_new.mean().item(), global_step)
                except Exception:
                    pass
                # Replay buffer size
                writer.add_scalar("Replay/Size", len(buffer), global_step)
                # Q value statistics
                try:
                    writer.add_scalar("Metrics/Q_New_Mean", q_new.mean().item(), global_step)
                    writer.add_scalar("Metrics/Q_New_Min", q_new.min().item(), global_step)
                    writer.add_scalar("Metrics/Q_New_Max", q_new.max().item(), global_step)
                except Exception:
                    pass
                # Action statistics per-dimension
                try:
                    a_stats = a_new.detach().cpu().mean(dim=0)
                    for i in range(a_stats.shape[0]):
                        writer.add_scalar(f"Action/Mean_dim{i}", float(a_stats[i].item()), global_step)
                except Exception:
                    pass
                # Gradient norms
                writer.add_scalar("GradNorm/Critic", q_grad_norm, global_step)
                writer.add_scalar("GradNorm/Policy", policy_grad_norm, global_step)

                # --- Accumulate per-episode metrics for CSV/reporting ---
                updates_count += 1
                try:
                    sum_q1_loss += float(q1_loss.item())
                    sum_q2_loss += float(q2_loss.item())
                    sum_policy_loss += float(policy_loss.item())
                    sum_alpha_loss += float(alpha_loss.item())
                    sum_q_new_mean += float(q_new.mean().item())
                    # q_next is computed earlier as the target Q (min of targets)
                    sum_q_target_mean += float(q_next.mean().item())
                    sum_gradnorm_critic += float(q_grad_norm)
                    sum_gradnorm_policy += float(policy_grad_norm)
                    sum_replay_size += float(len(buffer))
                except (AttributeError, ValueError) as e:
                    # Log specific errors instead of catching all exceptions silently.
                    # This helps in debugging if a tensor becomes None or has an incorrect type.
                    print(f"Warning: Could not log a metric at step {global_step}. Error: {e}")
                    # You might want to add default values here if a metric fails
                    # e.g., sum_q1_loss += 0.0
                    # For now, we just print the warning and continue.


        avg_alpha = ep_alpha_val / steps_in_ep
        avg_R1 = float(np.mean(ep_R1_list)) if ep_R1_list else 0.0
        avg_R_self = float(np.mean(ep_R_self_list)) if ep_R_self_list else 0.0
        avg_R3 = float(np.mean(ep_R3_list)) if ep_R3_list else 0.0
        avg_R4 = float(np.mean(ep_R4_list)) if ep_R4_list else 0.0

        # Tính phần thưởng trung bình mỗi bước để đánh giá hiệu suất tốt hơn
        avg_reward_per_step = ep_reward / steps_in_ep if steps_in_ep > 0 else 0.0

        # Compute per-episode averages for accumulated training metrics
        if updates_count > 0:
            q1_loss_avg = sum_q1_loss / updates_count
            q2_loss_avg = sum_q2_loss / updates_count
            policy_loss_avg = sum_policy_loss / updates_count
            alpha_loss_avg = sum_alpha_loss / updates_count
            q_new_mean_avg = sum_q_new_mean / updates_count
            q_target_mean_avg = sum_q_target_mean / updates_count
            gradnorm_critic_avg = sum_gradnorm_critic / updates_count
            gradnorm_policy_avg = sum_gradnorm_policy / updates_count
            replay_size_avg = sum_replay_size / updates_count
        else:
            q1_loss_avg = q2_loss_avg = policy_loss_avg = alpha_loss_avg = 0.0
            q_new_mean_avg = q_target_mean_avg = 0.0
            gradnorm_critic_avg = gradnorm_policy_avg = replay_size_avg = 0.0
        
        print(f"Ep {ep}: AvgReward={avg_reward_per_step:.2f}, R1={avg_R1:.2f}, R_self={avg_R_self:.2f}, R3={avg_R3:.2f}, R4={avg_R4:.2f}, Length={steps_in_ep}, External={ep_ext_collisions}, Self={ep_self_collisions}, Collisions={ep_collisions}")
        writer.add_scalar("Episode/Total_Reward", ep_reward, ep)
        writer.add_scalar("Episode/Avg_Reward_per_Step", avg_reward_per_step, ep)
        writer.add_scalar("Episode/AvgAlpha", avg_alpha, ep)
        writer.add_scalar("Episode/Length", steps_in_ep, ep)
        writer.add_scalar("Episode/R1_Avg", avg_R1, ep)
        writer.add_scalar("Episode/R_self_Avg", avg_R_self, ep)
        writer.add_scalar("Episode/R3_Avg", avg_R3, ep)
        writer.add_scalar("Episode/R4_Avg", avg_R4, ep)
        # Episode collision counters
        writer.add_scalar("Episode/ExternalCollisions", ep_ext_collisions, ep)
        writer.add_scalar("Episode/SelfCollisions", ep_self_collisions, ep)
        # Episode-level training metrics
        writer.add_scalar("Episode/Q1_loss_Avg", q1_loss_avg, ep)
        writer.add_scalar("Episode/Q2_loss_Avg", q2_loss_avg, ep)
        writer.add_scalar("Episode/Policy_loss_Avg", policy_loss_avg, ep)
        writer.add_scalar("Episode/Alpha_loss_Avg", alpha_loss_avg, ep)
        writer.add_scalar("Episode/Q_new_mean_Avg", q_new_mean_avg, ep)
        writer.add_scalar("Episode/Q_target_mean_Avg", q_target_mean_avg, ep)
        writer.add_scalar("Episode/GradNorm_Critic_Avg", gradnorm_critic_avg, ep)
        writer.add_scalar("Episode/GradNorm_Policy_Avg", gradnorm_policy_avg, ep)
        writer.add_scalar("Episode/ReplaySize_Avg", replay_size_avg, ep)
        writer.add_scalar("Episode/Collisions", ep_collisions, ep)
        writer.flush()
        
        with open(csv_path, "a", newline="") as f:
            csv.writer(f).writerow([
                ep,
                global_step,
                ep_reward,
                avg_reward_per_step,
                steps_in_ep,
                avg_R1,
                avg_R_self,
                avg_R3,
                avg_R4,
                ep_ext_collisions,
                ep_self_collisions,
                ep_collisions,
                q1_loss_avg,
                q2_loss_avg,
                policy_loss_avg,
                alpha_loss_avg,
                q_new_mean_avg,
                q_target_mean_avg,
                gradnorm_critic_avg,
                gradnorm_policy_avg,
                replay_size_avg,
                updates_count,
            ])
        
        ckpt_data = {
            "policy": policy.state_dict(), "q1": q1.state_dict(), "q2": q2.state_dict(),
            "q1_target": q1_target.state_dict(), "q2_target": q2_target.state_dict(),
            "policy_opt": policy_opt.state_dict(), "q_opt": q_opt.state_dict(),
            "alpha_opt": alpha_opt.state_dict(), "log_alpha": log_alpha.detach().cpu(),
            "global_step": global_step, "episode": ep, "best_reward": best_reward,
        }
        
        run_ckpt_dir = os.path.join(checkpoint_dir, run_name)
        os.makedirs(run_ckpt_dir, exist_ok=True)
        torch.save(ckpt_data, os.path.join(run_ckpt_dir, "latest.pth"))
        if ep_reward > best_reward:
            best_reward = ep_reward
            torch.save(ckpt_data, os.path.join(run_ckpt_dir, "best.pth"))
            print(f"  [BEST] Saved best checkpoint (reward={best_reward:.2f})")
        if (ep + 1) % 50 == 0:
            torch.save(ckpt_data, os.path.join(run_ckpt_dir, f"ckpt_ep_{ep+1}.pth"))

    writer.close(); env.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--resume-ckpt", type=str, default="")
    parser.add_argument("--reset-temp-on-resume", action="store_true", help="If resuming, reset temperature to initial value instead of loading from checkpoint.")
    parser.add_argument("--use-gui", action="store_true", help="Run with PyBullet GUI enabled.")
    parser.add_argument("--use-real-time", action="store_true", help="Enable PyBullet real-time simulation mode (setRealTimeSimulation). If not set, simulation runs as fast as possible.")
    parser.add_argument("--throttle-gui", action="store_true", help="When using GUI, throttle wall-clock speed slightly to reduce CPU usage.")
    parser.add_argument("--gui-draw-interval", type=int, default=20, help="Draw debug GUI every N control steps (larger = less drawing, faster GUI).")
    args = parser.parse_args()
    train_sac(args)