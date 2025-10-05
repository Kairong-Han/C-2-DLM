import re
import pandas as pd
from gsm8k import GSM8KDataset
from datasets import Dataset as HFDataset
import os
from parsers import Parser
from stg import STGDataset
import json

STG_SYSTEM_PROMPT = """
"""

class STGHDataset(GSM8KDataset):

    def __init__(
        self,
        tokenizer,
        num_examples=0,
        add_reasoning=False,
        system_prompt=STG_SYSTEM_PROMPT,
        subsample=256,
    ):
        cur_path = os.path.dirname(os.path.abspath(__file__))
        self.stg_path = f"{cur_path}/../dataset/STG_H_iid_test.jsonl"
        super().__init__(tokenizer, num_examples, add_reasoning, system_prompt, subsample)

    def load_test_dataset(self):
        """Load the Sudoku dataset from the CSV file."""
        self.dataset = []
        with open(self.stg_path, 'r') as f:
            for line in f:
                self.dataset.append(json.loads(line)) 


    def create_prompt(self, input_text):
        # Format similar to your chat function
        if self.num_examples > 0:
            prompt = f"{self.few_shot_prompt}\n\nQuestion: {input_text}\nAnswer:\n"
        else:
            prompt = input_text
        messages = [{"role": "user", "content": prompt}]
        user_input = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        return user_input

    def __getitem__(self, idx):
        """Get a sample from the dataset."""
        question = str(self.dataset[self.subsample[idx].item()]["input"])
        solution = str(self.dataset[self.subsample[idx].item()]["target"])

        prompt = self.create_prompt(question)
        return prompt, question, solution

class STGHOODDataset(GSM8KDataset):

    def __init__(
        self,
        tokenizer,
        num_examples=0,
        add_reasoning=False,
        system_prompt=STG_SYSTEM_PROMPT,
        subsample=256,
    ):
        cur_path = os.path.dirname(os.path.abspath(__file__))
        self.stg_path = f"{cur_path}/../dataset/STG_H_ood_test.jsonl"
        super().__init__(tokenizer, num_examples, add_reasoning, system_prompt, subsample)
    
    def load_test_dataset(self):
        """Load the Sudoku dataset from the CSV file."""
        self.dataset = []
        with open(self.stg_path, 'r') as f:
            for line in f:
                self.dataset.append(json.loads(line)) 


    def create_prompt(self, input_text):
        # Format similar to your chat function
        if self.num_examples > 0:
            prompt = f"{self.few_shot_prompt}\n\nQuestion: {input_text}\nAnswer:\n"
        else:
            prompt = input_text
        messages = [{"role": "user", "content": prompt}]
        user_input = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        return user_input

    def __getitem__(self, idx):
        """Get a sample from the dataset."""
        question = str(self.dataset[self.subsample[idx].item()]["input"])
        solution = str(self.dataset[self.subsample[idx].item()]["target"])

        prompt = self.create_prompt(question)
        return prompt, question, solution