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

from omegaconf import ListConfig
import os
from typing import List, Union

import pandas as pd

import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, PreTrainedTokenizer
from verl.utils.fs import copy_local_path_from_hdfs

from verl.utils.model import compute_position_id_with_mask
import verl.utils.torch_functional as verl_F


def _infer_task_type(data_source, ability=None):
    if not data_source:
        data_source = ""

    data_source = str(data_source)
    ability = "" if ability is None else str(ability).lower()

    if data_source.startswith("kk_logic"):
        return "kk"
    if data_source.startswith("code-r1") or data_source.startswith("bigcodebench"):
        return "code"
    if data_source.startswith("countdown"):
        return "countdown"
    if data_source.startswith("zebra"):
        return "zebra"
    if data_source.startswith("arc"):
        return "arc"
    if data_source in {"math_train", "math_dapo"} or data_source.startswith("math_dapo") or data_source.startswith("test"):
        return "math"
    if ability in {"math", "coding", "logic"}:
        return ability
    return None


def collate_fn(data_list: list[dict]) -> dict:
    tensors = {}
    non_tensors = {}

    for data in data_list:
        for key, val in data.items():
            if isinstance(val, torch.Tensor):
                if key not in tensors:
                    tensors[key] = []
                tensors[key].append(val)
            else:
                if key not in non_tensors:
                    non_tensors[key] = []
                non_tensors[key].append(val)

    for key, val in tensors.items():
        tensors[key] = torch.stack(val, dim=0)

    for key, val in non_tensors.items():
        non_tensors[key] = np.array(val, dtype=object)

    output = {}
    output.update(tensors)
    output.update(non_tensors)
    return output


def _extract_prompt_text(chat) -> str:
    if hasattr(chat, 'tolist') and not isinstance(chat, list):
        chat = chat.tolist()
    elif isinstance(chat, tuple):
        chat = list(chat)

    if not isinstance(chat, list) or len(chat) == 0:
        raise TypeError(f'Expected prompt chat to be a non-empty list, got {type(chat)}')

    first_turn = chat[0]
    if not isinstance(first_turn, dict) or 'content' not in first_turn:
        raise KeyError('Expected the first chat turn to contain a "content" field')

    return first_turn['content']


class RLHFDataset(Dataset):
    """
    We assume the dataset contains a column that contains prompts and other information
    """

    def __init__(self,
                 parquet_files: Union[str, List[str]],
                 tokenizer: PreTrainedTokenizer,
                 prompt_key='prompt',
                 max_prompt_length=1024,
                 filter_prompts=True,
                 cache_dir='~/.cache/verl/rlhf',
                 chat_template_func=None,
                 return_raw_chat=False,
                 truncation='error'):
        if not isinstance(parquet_files, (List, ListConfig)):
            parquet_files = [parquet_files]

        self.parquet_files = parquet_files
        self.cache_dir = os.path.expanduser(cache_dir)
        self.tokenizer = tokenizer

        self.prompt_key = prompt_key
        self.max_prompt_length = max_prompt_length
        self.filter_prompts = filter_prompts

        self.return_raw_chat = return_raw_chat
        self.chat_template_func = chat_template_func
        self.truncation = truncation

        self._download()
        self._read_files_and_tokenize()

    def _download(self):
        from verl.utils.fs import copy_local_path_from_hdfs
        for i, parquet_file in enumerate(self.parquet_files):
            self.parquet_files[i] = copy_local_path_from_hdfs(src=parquet_file, cache_dir=self.cache_dir)

    def _read_files_and_tokenize(self):
        dataframes = []
        for parquet_file in self.parquet_files:
            # read parquet files and cache
            dataframe = pd.read_parquet(parquet_file)
            dataframes.append(dataframe)
        self.dataframe = pd.concat(dataframes, ignore_index=True)

        print(f'original dataset len: {len(self.dataframe)}')

        if self.filter_prompts:
            prompt_lengths = self.dataframe[self.prompt_key].apply(self._get_prompt_token_length)
            valid_prompt_mask = prompt_lengths <= self.max_prompt_length
            num_filtered = int((~valid_prompt_mask).sum())
            if num_filtered > 0:
                max_filtered_length = int(prompt_lengths[~valid_prompt_mask].max())
                print(
                    f'filtered {num_filtered} prompts with prompt_length > {self.max_prompt_length}. '
                    f'max_filtered_prompt_length={max_filtered_length}'
                )
            self.dataframe = self.dataframe.loc[valid_prompt_mask].reset_index(drop=True)

        if len(self.dataframe) == 0:
            raise ValueError(
                f'No valid samples remain after filtering prompts with max_prompt_length={self.max_prompt_length}'
            )

        print(f'filter dataset len: {len(self.dataframe)}')

    def _get_prompt_token_length(self, chat) -> int:
        prompt_with_chat_template = _extract_prompt_text(chat)
        input_ids = self.tokenizer(prompt_with_chat_template, add_special_tokens=False)['input_ids']
        if len(input_ids) > 0 and isinstance(input_ids[0], list):
            return len(input_ids[0])
        return len(input_ids)

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, item):
        """
        Note that we also return the raw_input_ids so that it can be combined with other chat template
        """
        row_dict = self.dataframe.iloc[item].to_dict()
        data_source = row_dict.get("data_source")
        ability = row_dict.get("ability")
        extra_info = row_dict.get("extra_info", {})
        if not isinstance(extra_info, dict):
            extra_info = {}
        else:
            extra_info = dict(extra_info)

        inferred_type = _infer_task_type(data_source=data_source, ability=ability)
        if inferred_type is not None and "type" not in extra_info:
            extra_info["type"] = inferred_type
        if data_source is not None and "data_source" not in extra_info:
            extra_info["data_source"] = data_source
        row_dict["extra_info"] = extra_info

        chat = row_dict.pop(self.prompt_key)

        prompt_with_chat_template = _extract_prompt_text(chat)

        input_ids, attention_mask = verl_F.tokenize_and_postprocess_data(prompt=prompt_with_chat_template,
                                                                         tokenizer=self.tokenizer,
                                                                         max_length=self.max_prompt_length,
                                                                         pad_token_id=self.tokenizer.pad_token_id,
                                                                         left_pad=True,
                                                                         truncation=self.truncation)

        position_ids = compute_position_id_with_mask(attention_mask)

        row_dict['input_ids'] = input_ids[0]
        row_dict['attention_mask'] = attention_mask[0]
        row_dict['position_ids'] = position_ids[0]

        # encode prompts without chat template
        if self.return_raw_chat:
            row_dict['raw_prompt'] = chat.tolist()

        # add index for each prompt
        index = extra_info.get("index", 0)
        row_dict["index"] = index

        return row_dict
