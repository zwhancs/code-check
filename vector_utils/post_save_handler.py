# # post_save_handler.py
# import os
# import subprocess
# import threading
# import time
# import torch

# CHECKPOINT_DIR = "checkpoints/verl_dymatic_scale/DeepSeek-R1-Distill-Qwen-1.5B_function_rm2"
# VECTOR_DIR = "verl/vector"
# GGUF_FILE = os.path.join(VECTOR_DIR, "current.gguf")
# KEEP_STEPS = {70, 140, 210, 280}

# def occupy_gpu_memory(device="cuda:0", size_in_gb=30):
#     """返回一个占用 size_in_gb GiB 的 tensor 对象"""
#     num_elements = size_in_gb * (1024**3) // 4  # float32 占 4 bytes
#     dummy_tensor = torch.empty(int(num_elements), dtype=torch.float32, device=device)
#     return dummy_tensor

# def extract_step(name):
#     import re
#     match = re.match(r"global_step_(\d+)", name)
#     return int(match.group(1)) if match else None

# def get_latest_checkpoint():
#     steps = []
#     for name in os.listdir(CHECKPOINT_DIR):
#         step = extract_step(name)
#         if step is not None:
#             steps.append(step)
#     return max(steps) if steps else None

# def clean_old_checkpoints():
#     all_steps = []
#     step_to_dir = {}

#     for name in os.listdir(CHECKPOINT_DIR):
#         step = extract_step(name)
#         if step is not None:
#             step_to_dir[step] = os.path.join(CHECKPOINT_DIR, name)
#             all_steps.append(step)

#     all_steps_sorted = sorted(all_steps, reverse=True)
#     steps_to_keep = KEEP_STEPS.union(set(all_steps_sorted[:3]))

#     for step, path in step_to_dir.items():
#         if step not in steps_to_keep:
#             actor_dir = os.path.join(path, 'actor')
#             data_file = os.path.join(path, 'data.pt')
#             if os.path.exists(actor_dir):
#                 subprocess.run(["rm", "-rf", actor_dir])
#             if os.path.exists(data_file):
#                 os.remove(data_file)

# def run_post_checkpoint_ops():
#     latest_step = get_latest_checkpoint()
#     if latest_step is None:
#         print("[post_save_handler] No checkpoint found.")
#         return

#     checkpoint_path = os.path.join(CHECKPOINT_DIR, f"global_step_{latest_step}/actor")
#     print(f"[post_save_handler] Running GGUF generation for step {latest_step} on cuda:1")
#     env = os.environ.copy()
#     env["CUDA_VISIBLE_DEVICES"] = "0"
#     SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
#     GENERATE_SCRIPT = os.path.join(SCRIPT_DIR, "generate_gguf_v2.py")
#     try:
#         subprocess.run([
#             "python", GENERATE_SCRIPT,
#             "--checkpoint", checkpoint_path,
#             "--output", GGUF_FILE
#         ], check=True, env=env)

#         print("[post_save_handler] GGUF generated successfully.")
#         clean_old_checkpoints()
#         print("[post_save_handler] Old checkpoints cleaned.")
#     except Exception as e:
#         print(f"[post_save_handler] Error: {e}")

# # def run_post_checkpoint_ops():
# #     latest_step = get_latest_checkpoint()
# #     if latest_step is None:
# #         print("[post_save_handler] No checkpoint found.")
# #         return

# #     checkpoint_path = os.path.join(CHECKPOINT_DIR, f"global_step_{latest_step}/actor")
# #     print(f"[post_save_handler] Running GGUF generation for step {latest_step} on cuda:0")
# #     env = os.environ.copy()
# #     env["CUDA_VISIBLE_DEVICES"] = "4"
# #     SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# #     GENERATE_SCRIPT = os.path.join(SCRIPT_DIR, "generate_gguf_v2.py")

# #     # Step 1: 预占用显存
# #     try:
# #         dummy = occupy_gpu_memory(device="cuda:0", size_in_gb=30)
# #         print("[post_save_handler] Reserved 30GB GPU memory.")
# #     except Exception as e:
# #         print(f"[post_save_handler] Failed to reserve GPU memory: {e}")
# #         dummy = None

# #     try:
# #         # Step 2: 释放显存
# #         del dummy
# #         torch.cuda.empty_cache()
# #         print("[post_save_handler] Released reserved GPU memory.")

# #         # Step 3: 正式运行 GGUF 脚本
# #         subprocess.run([
# #             "python", GENERATE_SCRIPT,
# #             "--checkpoint", checkpoint_path,
# #             "--output", GGUF_FILE
# #         ], check=True, env=env)

# #         print("[post_save_handler] GGUF generated successfully.")

# #         # Step 4: 再次占用显存
# #         try:
# #             dummy = occupy_gpu_memory(device="cuda:0", size_in_gb=30)
# #             print("[post_save_handler] Re-occupied 30GB GPU memory.")
# #         except Exception as e:
# #             print(f"[post_save_handler] Failed to re-occupy GPU memory: {e}")

# #         # 清理旧checkpoint
# #         clean_old_checkpoints()
# #         print("[post_save_handler] Old checkpoints cleaned.")
# #     except Exception as e:
# #         print(f"[post_save_handler] Error during GGUF generation: {e}")

# # def run_post_checkpoint_ops_async():
# #     thread = threading.Thread(target=run_post_checkpoint_ops)
# #     thread.start()




import os
# os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3,7"
import subprocess
import torch
import time
# import GPUtil


# 默认路径，可以通过环境变量 VERL_CHECKPOINT_DIR 覆盖
DEFAULT_CHECKPOINT_DIR = "checkpoints/verl_dymatic_scale/tmp"
CHECKPOINT_DIR = os.environ.get("VERL_CHECKPOINT_DIR", DEFAULT_CHECKPOINT_DIR)
VECTOR_DIR = "verl/vector"
GGUF_FILE = os.path.join(VECTOR_DIR, "current.gguf")
KEEP_STEPS = {280}
gpu_holder_tensor = None  # 用于保存显存占位的全局变量


def extract_step(name):
    import re
    match = re.match(r"global_step_(\d+)", name)
    return int(match.group(1)) if match else None

def get_latest_checkpoint(checkpoint_dir=None):
    """
    获取最新的 checkpoint step
    
    Args:
        checkpoint_dir: Checkpoint 目录路径。如果为 None，则使用全局 CHECKPOINT_DIR
    """
    if checkpoint_dir is None:
        checkpoint_dir = CHECKPOINT_DIR
    
    if not os.path.exists(checkpoint_dir):
        print(f"[post_save_handler] Checkpoint directory does not exist: {checkpoint_dir}")
        return None
    
    steps = []
    for name in os.listdir(checkpoint_dir):
        step = extract_step(name)
        if step is not None:
            steps.append(step)
    return max(steps) if steps else None

def clean_old_checkpoints(checkpoint_dir=None):
    """
    清理旧的 checkpoint
    
    Args:
        checkpoint_dir: Checkpoint 目录路径。如果为 None，则使用全局 CHECKPOINT_DIR
    """
    if checkpoint_dir is None:
        checkpoint_dir = CHECKPOINT_DIR
    
    if not os.path.exists(checkpoint_dir):
        print(f"[post_save_handler] Checkpoint directory does not exist: {checkpoint_dir}")
        return
    
    all_steps = []
    step_to_dir = {}

    for name in os.listdir(checkpoint_dir):
        step = extract_step(name)
        if step is not None:
            step_to_dir[step] = os.path.join(checkpoint_dir, name)
            all_steps.append(step)

    all_steps_sorted = sorted(all_steps, reverse=True)
    steps_to_keep = KEEP_STEPS.union(set(all_steps_sorted[:3]))

    for step, path in step_to_dir.items():
        if step not in steps_to_keep:
            actor_dir = os.path.join(path, 'actor')
            data_file = os.path.join(path, 'data.pt')
            if os.path.exists(actor_dir):
                subprocess.run(["rm", "-rf", actor_dir])
            if os.path.exists(data_file):
                os.remove(data_file)

def occupy_gpu_memory(device="cuda:0", size_in_gb=30):
    num_elements = size_in_gb * (1024**3) // 4  # float32
    return torch.empty(int(num_elements), dtype=torch.float32, device=device)

def run_post_checkpoint_ops(checkpoint_dir=None):
    """
    运行 checkpoint 后的操作（生成 GGUF 文件等）
    
    Args:
        checkpoint_dir: Checkpoint 目录路径。如果为 None，则使用环境变量 VERL_CHECKPOINT_DIR 
                       或默认路径 CHECKPOINT_DIR
    """
    global gpu_holder_tensor  # 声明为全局变量
    
    # 确定使用的 checkpoint 目录
    if checkpoint_dir is None:
        checkpoint_dir = CHECKPOINT_DIR
    
    print(f"[post_save_handler] Using checkpoint directory: {checkpoint_dir}")

    latest_step = get_latest_checkpoint(checkpoint_dir)
    if latest_step is None:
        print("[post_save_handler] No checkpoint found.")
        return

    checkpoint_path = os.path.join(checkpoint_dir, f"global_step_{latest_step}/actor")
    print(f"[post_save_handler] Running GGUF generation for step {latest_step} on cuda:0")
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"
    # # 动态获取当前可见的 GPU 设备列表
    # n_gpus = torch.cuda.device_count()
    # gpu_list = ",".join(str(i) for i in range(n_gpus))
    # env["CUDA_VISIBLE_DEVICES"] = gpu_list
    # print(f"[post_save_handler] Using GPUs: {gpu_list}")
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    GENERATE_SCRIPT = os.path.join(SCRIPT_DIR, "generate_gguf_v3.py")

    try:
        # Step 1: 如果之前占用了显存，先释放
        # if gpu_holder_tensor is not None:
        #     print("[post_save_handler] Releasing previously reserved GPU memory...")
        #     del gpu_holder_tensor
        #     torch.cuda.empty_cache()
        #     gpu_holder_tensor = None
        # release_gpu_memory()
        # Step 2: 跑 generate 脚本
        # wait_for_gpu_memory(threshold_mb=25000)
        subprocess.run([
            "python", GENERATE_SCRIPT,
            "--checkpoint", checkpoint_path,
            "--output", GGUF_FILE
        ], check=True, env=env)

        print("[post_save_handler] GGUF generated successfully.")
        # reserve_gpu_memory(size_gb=20)
        # # Step 3: 重新占用显存
        # try:
        #     gpu_holder_tensor = occupy_gpu_memory(device="cuda:0", size_in_gb=30)
        #     print("[post_save_handler] Reserved 30GB GPU memory.")
        # except Exception as e:
        #     print(f"[post_save_handler] Failed to reserve GPU memory: {e}")

        # Step 4: 清 checkpoint
        clean_old_checkpoints(checkpoint_dir)
        print("[post_save_handler] Old checkpoints cleaned.")
    except Exception as e:
        print(f"[post_save_handler] Error during GGUF generation: {e}")
