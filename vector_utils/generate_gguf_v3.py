# -*- coding: utf-8 -*-
import os
os.environ["VLLM_USE_V1"] = "0"
import gc
import torch
import argparse
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
import gguf
import json
import subprocess
from vllm import LLM, SamplingParams
import shutil
from math_verify import LatexExtractionConfig, parse, verify
from math_verify.metric import math_metric
from math_verify.parser import LatexExtractionConfig, ExprExtractionConfig
# 清空保存的 HuggingFace 模型目录
def clear_hf_save_dir(hf_save_dir):
    for filename in os.listdir(hf_save_dir):
        file_path = os.path.join(hf_save_dir, filename)
        try:
            if os.path.isfile(file_path) or os.path.islink(file_path):
                os.unlink(file_path)  # 删除文件或软链接
            elif os.path.isdir(file_path):
                shutil.rmtree(file_path)  # 删除子目录
        except Exception as e:
            print(f"删除 {file_path} 失败: {e}")



def get_hidden_states(sens, tokenizer, model, layer_id, device, max_batch_size=2):
    # 先过滤掉 token 长度 >= 8190 的句子（确保回答完整）
    filtered_sens = []
    for sen in sens:
        tokenized = tokenizer(sen, return_tensors="pt")
        if len(tokenized["input_ids"][0]) < 8190:
            filtered_sens.append(sen)
    
    if not filtered_sens:
        return [], None  # 若无句子满足条件，返回空

    all_hidden_states = []
    all_filtered_sens = []

    with torch.no_grad():
        for i in range(0, len(filtered_sens), max_batch_size):
            batch_sens = filtered_sens[i:i + max_batch_size]
            inputs = tokenizer(batch_sens, return_tensors="pt", padding=True, truncation=True).to(device)
            outputs = model(**inputs, output_hidden_states=True)

            hidden_layer = outputs.hidden_states[layer_id].to(torch.float32)  # [btz, seq_len, dim]
            attention_mask = inputs["attention_mask"].unsqueeze(-1).to(torch.float32)  # [btz, seq_len, 1]

            # 将 padding token 的隐藏状态置零
            masked_hidden = hidden_layer * attention_mask  # [btz, seq_len, dim]
            lengths = attention_mask.sum(dim=1)  # [btz, 1]

            # 防止除以 0（虽然 mask 应该不为0）
            lengths = lengths.clamp(min=1)

            # 计算平均
            avg_hidden = masked_hidden.sum(dim=1) / lengths  # [btz, dim]

            all_hidden_states.append(avg_hidden)
            all_filtered_sens.extend(batch_sens)

            del inputs, outputs

    hidden_states = torch.cat(all_hidden_states, dim=0)  # 拼接所有 batch 的 hidden_states
    return all_filtered_sens, hidden_states


def get_single_hidden_state(sen, tokenizer, model, layer_id, device):
    """
    计算单个句子的hidden state（平均池化）
    返回: hidden_state tensor [dim] 或 None
    注意：对于单个句子，attention_mask应该全是1，不会有padding
    """
    with torch.no_grad():
        inputs = tokenizer(sen, return_tensors="pt").to(device)
        outputs = model(**inputs, output_hidden_states=True)
        
        hidden_layer = outputs.hidden_states[layer_id].to(torch.float32)  # [1, seq_len, dim]
        seq_len = hidden_layer.size(1)  # 序列长度
        
        # 对于单个句子，没有padding，直接计算平均
        if seq_len == 0:
            return None
        
        # 计算平均（所有token的平均）
        avg_hidden = hidden_layer.mean(dim=1)  # [1, dim]
        
        del inputs, outputs
        
        return avg_hidden[0]  # [dim]


def compute_score(model_output: str, ground_truth: str) -> bool:
    verify_func = math_metric(
        gold_extraction_target=(LatexExtractionConfig(),),
        pred_extraction_target=(ExprExtractionConfig(), LatexExtractionConfig()),
    )
    ret_score = 0.

    # Wrap the ground truth in \boxed{} format for verification
    ground_truth_boxed = "\\boxed{" + ground_truth + "}"
    try:
        ret_score, _ = verify_func([ground_truth_boxed], [model_output])
    except Exception as e:
        pass

    return ret_score



def compute_contrast_vector(short_sens, short_hidden, long_sens, long_hidden, tokenizer):
    if len(short_sens) == 0 or len(long_sens) == 0:
        return None

    short_lens = [len(tokenizer(s, return_tensors="pt")["input_ids"][0]) for s in short_sens]
    long_lens = [len(tokenizer(s, return_tensors="pt")["input_ids"][0]) for s in long_sens]

    short_sorted = sorted(range(len(short_sens)), key=lambda i: short_lens[i])
    long_sorted = sorted(range(len(long_sens)), key=lambda i: long_lens[i], reverse=True)

    # 至少要有1个短+1个长，且长度差异足够大
    short_idx = short_sorted[0]
    long_idx = long_sorted[0]

    length_diff = abs(long_lens[long_idx] - short_lens[short_idx])
    if length_diff < 500:
        print('length difference too small', length_diff)
        return None

    short_vec = short_hidden[short_idx]
    long_vec = long_hidden[long_idx]

    return short_vec - long_vec


def compute_single_sample_vector(correct_sens, incorrect_sens, tokenizer, model, layer_id, device):
    """
    计算单个样本的contrast vector
    要求：
    1. 如果全对或全错，返回None
    2. 对于正确答案，选择token数量最少的（且<8190）
    3. 对于错误答案，选择token数量最多的（且<8190）
    4. 计算hidden state并做差
    """
    # 如果全对或全错，返回None
    if len(correct_sens) == 0 or len(incorrect_sens) == 0:
        return None
    
    # 过滤并选择正确答案（token数量最少的，且<8190）
    valid_correct = []
    for sen in correct_sens:
        tokenized = tokenizer(sen, return_tensors="pt")
        token_len = len(tokenized["input_ids"][0])
        if token_len < 8190:
            valid_correct.append((sen, token_len))
    
    # 过滤并选择错误答案（token数量最多的，且<8190）
    valid_incorrect = []
    for sen in incorrect_sens:
        tokenized = tokenizer(sen, return_tensors="pt")
        token_len = len(tokenized["input_ids"][0])
        if token_len < 8190:
            valid_incorrect.append((sen, token_len))
    
    # 如果过滤后没有有效答案，返回None
    if len(valid_correct) == 0 or len(valid_incorrect) == 0:
        return None
    
    # 选择token数量最少的正确答案
    valid_correct.sort(key=lambda x: x[1])
    selected_correct_sen = valid_correct[0][0]
    correct_token_len = valid_correct[0][1]
    
    # 选择token数量最多的错误答案
    valid_incorrect.sort(key=lambda x: x[1], reverse=True)
    selected_incorrect_sen = valid_incorrect[0][0]
    incorrect_token_len = valid_incorrect[0][1]
    
    # 检查token数量差是否>=500
    token_diff = incorrect_token_len - correct_token_len
    if token_diff < 500:
        print(f'token数量差太小: {token_diff} < 500，跳过该样本')
        return None
    
    # 直接计算单个句子的hidden states
    correct_hidden = get_single_hidden_state(selected_correct_sen, tokenizer, model, layer_id, device)
    incorrect_hidden = get_single_hidden_state(selected_incorrect_sen, tokenizer, model, layer_id, device)
    
    if correct_hidden is None or incorrect_hidden is None:
        return None
    
    # 计算contrast vector: 正确中最短的 - 错误中最长的
    return correct_hidden - incorrect_hidden


def generate_vector_from_model(checkpoint_path, output_path, hf_save_dir, layer_id = 19, device="cuda:0"):
    # dataset
    # HF_MODEL_PATH = "/data/hanzhuowen/model/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
    HF_MODEL_PATH = "/mnt/dolphinfs/ssd_pool/docker/user/hadoop-nlp-sh02/hadoop-aipnlp/LA/hanzhuowen02/models/huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
    # HF_MODEL_PATH = "/mnt/dolphinfs/ssd_pool/docker/user/hadoop-nlp-sh02/hadoop-aipnlp/LA/hanzhuowen02/models/huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"

    data_path = "deepscaler.json"
    with open(data_path, 'r') as file:
        all_data = json.load(file)
    import random
    # model
    # model = AutoModelForCausalLM.from_pretrained(checkpoint_path, torch_dtype=torch.float16).to(device)
    # model.save_pretrained(hf_save_dir)
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    MERGE_SCRIPT = os.path.join(SCRIPT_DIR, "model_merger.py")
    subprocess.run([
        "python", MERGE_SCRIPT,
        "--backend", "fsdp",
        "--hf_model_path", HF_MODEL_PATH,
        "--local_dir", checkpoint_path,
        "--target_dir", hf_save_dir
    ], check=True)
    tokenizer_files = ["tokenizer_config.json", "tokenizer.json"]
    for file in tokenizer_files:
        subprocess.run(["cp", f"{HF_MODEL_PATH}/{file}", hf_save_dir], check=True)
    # delete
    # del model
    # gc.collect()
    # torch.cuda.empty_cache()
    # vllm
    tokenizer = AutoTokenizer.from_pretrained(HF_MODEL_PATH)
    # tp_size = torch.cuda.device_count() if torch.cuda.is_available() else 1
    llm = LLM(model=hf_save_dir, gpu_memory_utilization=0.6, max_model_len=16384, tensor_parallel_size=4)
    # llm = LLM(model="/data/hanzhuowen/models/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", gpu_memory_utilization=0.55, max_model_len=16384)
    sampling_params = SamplingParams(temperature=0.6, top_p=0.95,top_k=20, max_tokens=8192, n=16)
    
    # 初始化模型（用于后续计算hidden states）
    model = AutoModelForCausalLM.from_pretrained(hf_save_dir, torch_dtype=torch.float16).to(device)
    
    # 循环策略：确保收集到10个有效的vector
    vector_total = []
    target_count = 5
    used_indices = set()  # 记录已使用的数据索引
    batch_size = 30  # 每次处理的数据量
    batch_num = 0  # 批次计数器
    
    print(f"开始循环处理数据，目标收集 {target_count} 个有效vector...")
    
    while len(vector_total) < target_count:
        # 从剩余数据中随机选择
        available_indices = [i for i in range(len(all_data)) if i not in used_indices]
        current_batch_size = batch_size
        if len(available_indices) < batch_size:
            print(f"警告：可用数据不足，仅剩 {len(available_indices)} 条数据")
            if len(available_indices) == 0:
                print("错误：数据集已用完，无法收集足够的有效vector")
                break
            current_batch_size = len(available_indices)
        
        # 随机选择一批数据
        sampled_indices = random.sample(available_indices, current_batch_size)
        used_indices.update(sampled_indices)
        data = [all_data[i] for i in sampled_indices]
        batch_num += 1
        
        print(f"\n处理第 {batch_num} 批数据，当前已收集 {len(vector_total)}/{target_count} 个有效vector")
        
        # vllm-generate
        promblems = [d["problem"] for d in data]
        answers = [d["answer"] for d in data]
        # template_add = "<think>\\n"
        text_total = []
        for prompt in promblems:
            messages = [
                {"role": "user", "content": prompt},
            ]
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
            text_total.append(text) # + template_add)
        outputs = llm.generate(text_total, sampling_params)
        qa_total = []
        for output in outputs:
            qa_per_question = []
            question = output.prompt
            for completion in output.outputs:
                answer = completion.text
                qa_per_question.append([question, answer])
            qa_total.append(qa_per_question)
        
        # hidden-state: 对每个问题计算vector
        for i, qa_sample in enumerate(qa_total):
            correct_sens = []
            incorrect_sens = []

            # 分类正确和错误的答案
            for q, a in qa_sample:
                full_text = q + a
                if compute_score(a, answers[i]) == 1.0:
                    correct_sens.append(full_text)
                else:
                    incorrect_sens.append(full_text)
            
            print(f'问题 {i+1}: correct num={len(correct_sens)}, incorrect num={len(incorrect_sens)}')
            
            # 如果全对或全错，跳过这条样本
            if len(correct_sens) == 0 or len(incorrect_sens) == 0:
                print(f'问题 {i+1}: 全对或全错，跳过该样本')
                continue
            
            # 计算该样本的vector
            vector = compute_single_sample_vector(correct_sens, incorrect_sens, tokenizer, model, layer_id, device)
            if vector is None:
                print(f'问题 {i+1}: 无法计算vector（可能是过滤后无有效答案）')
            else:
                vector_total.append(vector)
                print(f'问题 {i+1}: 成功计算vector，当前已收集 {len(vector_total)}/{target_count} 个有效vector')
                if len(vector_total) >= target_count:
                    print(f"已收集到 {target_count} 个有效vector，停止处理")
                    break

            torch.cuda.empty_cache()
            gc.collect()
        
        # 如果已经收集到足够的vector，跳出循环
        if len(vector_total) >= target_count:
            break
    
    # 只取前10个vector（如果收集了更多）
    vector_total = vector_total[:target_count]
    print('共有多少sample参与计算：', len(vector_total))
    
    # delete llm
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    vector_mean = torch.stack(vector_total,dim=0).mean(dim=0)
    print(vector_mean)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    # 转换成 dict[int, np.ndarray] 结构
    vector_dict = {layer_id: vector_mean.cpu().numpy()}
    # 写入 
    # path = "/data2/hanzhuowen/reason/AdaptThink_vector/vector/current.gguf"
    arch = "controlvector"

    try:
        writer = gguf.GGUFWriter(output_path, arch)
        writer.add_string(f"{arch}.model_hint", "Qwen2ForCausalLM")
        writer.add_uint32(f"{arch}.layer_count", len(vector_dict))
        for layer in vector_dict.keys():
            writer.add_tensor(f"direction.{layer}", vector_dict[layer])
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        print("写入tmp.gguf成功，路径：", output_path)
    except Exception as e:
        print("写入tmp.gguf失败，错误：", e)
    clear_hf_save_dir(hf_save_dir)



# ======== 主函数 ========
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint (global_step_X)")
    parser.add_argument("--output", type=str, required=True, help="Output gguf file path")
    args = parser.parse_args()

    # hf_save_dir = "/tmp/hf_model_converted"
    hf_save_dir = "tmp/hf_model_converted"
    if not os.path.exists(hf_save_dir):
        os.makedirs(hf_save_dir)
    clear_hf_save_dir(hf_save_dir)
    generate_vector_from_model(args.checkpoint, args.output, hf_save_dir, layer_id = 19, device="cuda:0")
