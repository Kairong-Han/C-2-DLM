import re
import pandas as pd
from gsm8k import GSM8KDataset
from datasets import Dataset as HFDataset
import os
from parsers import Parser
import json

# STG_SYSTEM_PROMPT = """You are a expert. You will be given a single choice question to solve. Please wrap the final choice (A, B, C or D) in a \\boxed{}."""

STG_SYSTEM_PROMPT=""" 
You are an expert in STEM. You will be given a question to solve. Solve it step by step. Wrap the final answer in a \\boxed{}.
"""

class MMLUDataset(GSM8KDataset):

    def __init__(
        self,
        tokenizer,
        num_examples=0,
        add_reasoning=False,
        system_prompt=STG_SYSTEM_PROMPT,
        subsample=-1,
    ):
        cur_path = os.path.dirname(os.path.abspath(__file__))
        self.stg_path = f"{cur_path}/../dataset/mmlu_stem_test.jsonl" #路径
        super().__init__(tokenizer, num_examples, add_reasoning, STG_SYSTEM_PROMPT, subsample)

    def load_test_dataset(self):
        """Load the Sudoku dataset from the CSV file."""
        self.dataset = []
        with open(self.stg_path, 'r') as f:
            for line in f:
                self.dataset.append(json.loads(line)) 


    def create_prompt(self, input_text):
        # Format similar to your chat function
        if self.num_examples > 0:
            prompt = f"{self.few_shot_prompt}\n\n##Question: {input_text}\n##Answer:\n"
        else:
            prompt = input_text
        messages = [{"role": "user", "content": prompt}]
        user_input = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        return user_input

    def __getitem__(self, idx):
        """Get a sample from the dataset."""
        question = str(self.dataset[self.subsample[idx].item()]["problem"])
        solution = str(self.dataset[self.subsample[idx].item()]["solution"])

        prompt = self.create_prompt(STG_SYSTEM_PROMPT+"\n"+question)
        return prompt, question, solution