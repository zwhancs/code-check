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
import GPUtil


CHECKPOINT_DIR = "checkpoints/verl_dymatic_scale/Deepseek-R1-Distill-Qwen-1.5B_function_8k_vis_scale1"
VECTOR_DIR = "verl/vector"
GGUF_FILE = os.path.join(VECTOR_DIR, "current.gguf")
KEEP_STEPS = {280}
gpu_holder_tensor = None  # 用于保存显存占位的全局变量
def wait_for_gpu_memory(threshold_mb=25000, wait_time=40):
    while True:
        gpus = GPUtil.getGPUs()
        available_mem = gpus[0].memoryFree
        if available_mem > threshold_mb:
            break
        print(f"[WAIT] GPU Free: {available_mem:.2f} MB < {threshold_mb} MB, waiting {wait_time}s...")
        time.sleep(wait_time)

def reserve_gpu_memory(size_gb=30):
    global gpu_holder_tensor
    print('==========================')
    n_gpus = torch.cuda.device_count()
    print(f"当前程序可见的 GPU 数量: {n_gpus}")
    print('==========================')
    print(torch.cuda.current_device())
    print('==========================')
    if gpu_holder_tensor is None:
        print(f"[gpu] Reserving {size_gb} GB GPU memory")
        num_elements = (size_gb * 1024**3) // 4
        gpu_holder_tensor = torch.empty(int(num_elements), dtype=torch.float32, device="cuda:0")
    else:
        print("[gpu] Already reserved.")

def release_gpu_memory():
    global gpu_holder_tensor
    if gpu_holder_tensor is not None:
        print("[gpu] Releasing GPU memory")
        del gpu_holder_tensor
        gpu_holder_tensor = None
        torch.cuda.empty_cache()

def extract_step(name):
    import re
    match = re.match(r"global_step_(\d+)", name)
    return int(match.group(1)) if match else None

def get_latest_checkpoint():
    steps = []
    for name in os.listdir(CHECKPOINT_DIR):
        step = extract_step(name)
        if step is not None:
            steps.append(step)
    return max(steps) if steps else None

def clean_old_checkpoints():
    all_steps = []
    step_to_dir = {}

    for name in os.listdir(CHECKPOINT_DIR):
        step = extract_step(name)
        if step is not None:
            step_to_dir[step] = os.path.join(CHECKPOINT_DIR, name)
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

def run_post_checkpoint_ops():
    global gpu_holder_tensor  # 声明为全局变量

    latest_step = get_latest_checkpoint()
    if latest_step is None:
        print("[post_save_handler] No checkpoint found.")
        return

    checkpoint_path = os.path.join(CHECKPOINT_DIR, f"global_step_{latest_step}/actor")
    print(f"[post_save_handler] Running GGUF generation for step {latest_step} on cuda:0")
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "4"
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    GENERATE_SCRIPT = os.path.join(SCRIPT_DIR, "generate_gguf_v2.py")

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
        clean_old_checkpoints()
        print("[post_save_handler] Old checkpoints cleaned.")
    except Exception as e:
        print(f"[post_save_handler] Error during GGUF generation: {e}")
