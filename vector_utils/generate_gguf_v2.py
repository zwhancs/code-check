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
    # 先过滤掉 token 长度 >= 8100 的句子
    filtered_sens = []
    for sen in sens:
        tokenized = tokenizer(sen, return_tensors="pt")
        if len(tokenized["input_ids"][0]) < 8100:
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


def generate_vector_from_model(checkpoint_path, output_path, hf_save_dir, layer_id = 19, device="cuda:0"):
    # dataset
    # HF_MODEL_PATH = "/data/hanzhuowen/model/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
    HF_MODEL_PATH = "/mnt/dolphinfs/ssd_pool/docker/user/hadoop-nlp-sh02/hadoop-aipnlp/LA/hanzhuowen02/models/huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
    # HF_MODEL_PATH = "/mnt/dolphinfs/ssd_pool/docker/user/hadoop-nlp-sh02/hadoop-aipnlp/LA/hanzhuowen02/models/huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"

    data_path = "deepscaler.json"
    with open(data_path, 'r') as file:
        data = json.load(file)
    # data = data[:10] #problem answer
    # i_valid = [8, 19, 22, 49, 58, 64, 65, 67, 75, 84, 92, 99, 101, 104, 119, 126, 131, 142, 155, 158, 168, 178, 185, 192]
    # i_valid = i_valid[:10]
    # data = [data[i] for i in i_valid] # difficult data
    # 不同难度采样10条样本计算vector
    l2 = [297, 316, 351, 364, 221, 230, 271, 280, 336, 347, 378, 383, 270, 272, 286, 399, 218, 241, 252, 263, 328, 349, 359, 375, 283, 386, 254, 257, 267, 374]
    l3 = [324, 298, 357, 377, 225, 207, 269, 300, 234, 220, 242, 301]
    l4 = [212, 216, 253, 206, 348, 368, 190, 276, 325, 358, 390]
    l5 = [209, 311, 273, 352, 370, 163, 315, 332, 360, 380, 391, 3, 4, 5, 40, 132, 156, 161, 168, 205, 278, 318, 340, 342, 354, 396, 2, 9, 26, 35, 65, 81, 83, 96, 100, 107, 115, 121, 177, 186, 187, 198, 264, 266, 312]
    import random
    sampled_indices = (
        random.sample(l2, 1) +
        random.sample(l3, 1) +
        random.sample(l4, 1) +
        random.sample(l5, 7)
    )
    data = [data[i] for i in sampled_indices]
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
    llm = LLM(model=hf_save_dir, gpu_memory_utilization=0.6, max_model_len=16384)
    # llm = LLM(model="/data/hanzhuowen/models/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", gpu_memory_utilization=0.55, max_model_len=16384)
    sampling_params = SamplingParams(temperature=0.6, top_p=0.95,top_k=20, max_tokens=8192, n=16)
    # vllm-generate
    promblems = [d["problem"] for d in data]
    answers = [d["answer"] for d in data]
    template_add = "<think>\\n"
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
        text_total.append(text + template_add)
    outputs = llm.generate(text_total, sampling_params)
    qa_total = []
    for output in outputs:
        qa_per_question = []
        question = output.prompt
        for completion in output.outputs:
            answer = completion.text
            qa_per_question.append([question, answer])
        qa_total.append(qa_per_question)
    # delete
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    model = AutoModelForCausalLM.from_pretrained(hf_save_dir, torch_dtype=torch.float16).to(device)
    # hidden-state
    vector_total = []
    for i, qa_sample in enumerate(qa_total):
        correct_sens = []
        incorrect_sens = []

        for q, a in qa_sample:
            full_text = q + a
            # full_text = a
            if compute_score(a, answers[i]) == 1.0:
                correct_sens.append(full_text)
            else:
                incorrect_sens.append(full_text)
        print('correct num', len(correct_sens))
        print('incorrect num', len(incorrect_sens))
        # 分别计算 hidden states
        short_sens, short_hidden = get_hidden_states(correct_sens, tokenizer, model, layer_id, device)
        long_sens, long_hidden = get_hidden_states(incorrect_sens, tokenizer, model, layer_id, device)
        print('correct&<8100', len(short_sens))
        print('incorrect&<8100', len(incorrect_sens))
        vector = compute_contrast_vector(short_sens, short_hidden, long_sens, long_hidden, tokenizer)
        if vector is None:
            print('return None')
        else:
            vector_total.append(vector)

        torch.cuda.empty_cache()
        gc.collect()
    print('共有多少sample参与计算：', len(vector_total))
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
