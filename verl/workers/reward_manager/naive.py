# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from collections import defaultdict

import torch

from verl import DataProto
from verl.utils.reward_score import default_compute_score
from verl.workers.reward_manager import register
import numpy as np


@register("naive")
class NaiveRewardManager:
    """The reward manager."""

    def __init__(self, tokenizer, num_examine, compute_score=None, reward_fn_key="data_source") -> None:
        """
        Initialize the NaiveRewardManager instance.

        Args:
            tokenizer: The tokenizer used to decode token IDs into text.
            num_examine: The number of batches of decoded responses to print to the console for debugging purpose.
            compute_score: A function to compute the reward score. If None, `default_compute_score` will be used.
            reward_fn_key: The key used to access the data source in the non-tensor batch data. Defaults to
                "data_source".
        """
        self.tokenizer = tokenizer  # Store the tokenizer for decoding token IDs
        self.num_examine = num_examine  # the number of batches of decoded responses to print to the console
        self.compute_score = compute_score or default_compute_score
        self.reward_fn_key = reward_fn_key  # Store the key for accessing the data source
    
    # def sigmoid(self, x):
    #     return 1 / (1 + np.exp(-x))
    
    def __call__(self, data: DataProto, return_dict=False):
        """We will expand this function gradually based on the available datasets"""

        # If there is rm score, we directly return rm score. Otherwise, we compute via rm_score_fn
        if "rm_scores" in data.batch.keys():
            if return_dict:
                return {"reward_tensor": data.batch["rm_scores"]}
            else:
                return data.batch["rm_scores"]

        reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
        reward_extra_info = defaultdict(list)

        already_print_data_sources = {}
        # # ===drop===
        # # all_indices = data.non_tensor_batch["index"] #[14268, 14268, 14268, ..., 7064, 7064, 7064]
        # # # attention_mask
        # # attention_mask = data.batch["attention_mask"] #[1024, 17408]
        # # # responses
        # # responses = data.batch["responses"] #[1024, 16384]
        # # all_indices = np.array(data.non_tensor_batch["index"])
        # # ===drop===

        # num_data = len(data)
        # prompt_response_lens = defaultdict(list)

        # for i in range(num_data):
        #     data_item = data[i]
        #     prompt_len = data_item.batch["prompts"].shape[-1]
        #     valid_response_len = data_item.batch["attention_mask"][prompt_len:].sum().item()
        #     prompt_response_lens[data_item.non_tensor_batch["index"]].append(valid_response_len)

        for i in range(len(data)):
            data_item = data[i]  # DataProtoItem
            # current_index = data_item.non_tensor_batch["index"] #14268
            # lens = np.array(prompt_response_lens[current_index])
            # mean_len = lens.mean()
            # std_len = lens.std() + 1e-7
            # # ===drop===
            # # same_index_mask = all_indices == current_index #[True,  True,  True, ..., False, False, False]
            # # valid_lengths = []
            # # for idx in range(len(same_index_mask)):
            # #     if same_index_mask[idx]:
            # #         prompt_len = data[idx].batch["prompts"].shape[-1]
            # #         valid_response_len = data[idx].batch["attention_mask"][prompt_len:].sum().item()
            # #         valid_lengths.append(valid_response_len)
            # # ===drop===
            prompt_ids = data_item.batch["prompts"]

            prompt_length = prompt_ids.shape[-1]

            valid_prompt_length = data_item.batch["attention_mask"][:prompt_length].sum()
            valid_prompt_ids = prompt_ids[-valid_prompt_length:]

            response_ids = data_item.batch["responses"]
            valid_response_length = data_item.batch["attention_mask"][prompt_length:].sum()
            valid_response_ids = response_ids[:valid_response_length]

            # decode
            prompt_str = self.tokenizer.decode(valid_prompt_ids, skip_special_tokens=True)
            response_str = self.tokenizer.decode(valid_response_ids, skip_special_tokens=True)

            ground_truth = data_item.non_tensor_batch["reward_model"]["ground_truth"]
            data_source = data_item.non_tensor_batch[self.reward_fn_key]
            extra_info = data_item.non_tensor_batch.get("extra_info", {})
            num_turns = data_item.non_tensor_batch.get("__num_turns__", None)
            extra_info["num_turns"] = num_turns

            score = self.compute_score(
                data_source=data_source,
                solution_str=response_str,
                ground_truth=ground_truth,
                extra_info=extra_info,
            )

            if isinstance(score, dict):
                reward = score["score"]
                # if reward > 0:
                #     relative_length = (valid_response_length - mean_len) / std_len
                #     reward = reward * (1 - 0.1 * self.sigmoid(relative_length))
                # else:
                #     reward = 0.0
                # Store the information including original reward
                for key, value in score.items():
                    reward_extra_info[key].append(value)
            else:
                reward = score

            reward_tensor[i, valid_response_length - 1] = reward

            if data_source not in already_print_data_sources:
                already_print_data_sources[data_source] = 0

            if already_print_data_sources[data_source] < self.num_examine:
                already_print_data_sources[data_source] += 1
                print("[prompt]", prompt_str)
                print("[response]", response_str)
                print("[ground_truth]", ground_truth)
                if isinstance(score, dict):
                    for key, value in score.items():
                        print(f"[{key}]", value)
                else:
                    print("[score]", score)

        if return_dict:
            return {
                "reward_tensor": reward_tensor,
                "reward_extra_info": reward_extra_info,
            }
        else:
            return reward_tensor
