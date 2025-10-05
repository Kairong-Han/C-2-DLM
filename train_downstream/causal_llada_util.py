import json
from torch.utils.data import Dataset
import tqdm
import torch
import torch.nn.functional as F


def mask_answer_tokens(input_ids, labels,  mask_prob, mask_token_id=126366):
    answer_mask = labels != -100 
    mask_positions = torch.zeros_like(labels, dtype=torch.bool).to(input_ids.device)
    mask_positions[answer_mask] = torch.rand(answer_mask.sum()).to(input_ids.device) < mask_prob
    masked_input_ids = input_ids.clone().to(input_ids.device)
    masked_input_ids[mask_positions] = mask_token_id
    new_labels = torch.full_like(labels, -100).to(input_ids.device)
    new_labels[mask_positions] = labels[mask_positions]

    return masked_input_ids.to(input_ids.device), new_labels.to(input_ids.device)


def masked_samplewise_cross_entropy(logits, labels, ignore_index=-100):
    B, L, C = logits.shape
    logits_flat = logits.view(-1, C)
    labels_flat = labels.view(-1)
    loss_per_token = F.cross_entropy(logits_flat, labels_flat, ignore_index=ignore_index, reduction='none')
    loss_per_token = loss_per_token.view(B, L)
    mask = (labels != ignore_index).float()
    loss_per_sample = (loss_per_token * mask).sum(dim=1) / (mask.sum(dim=1) + 1e-8)
    final_loss = loss_per_sample.mean()
    return final_loss

def diffusion_loss_tokenwise(logits, labels, t, ignore_index=-100):
    B, L, C = logits.shape
    logits_flat = logits.view(-1, C) 
    labels_flat = labels.view(-1)
    loss_per_token = F.cross_entropy(logits_flat, labels_flat, reduction='none', ignore_index=ignore_index)
    loss_per_token = loss_per_token.view(B, L)
    mask = (labels != ignore_index).float()
    total_valid_tokens = mask.sum()
    loss_per_token = (loss_per_token / t) 
    total_valid_tokens = total_valid_tokens + 1e-8 
    final_loss = loss_per_token.sum() / total_valid_tokens
    return final_loss


def compute_attention_constraint_loss_batch(mask, attention_map, alpha, beta=10,Amp=1,print_detail=False,loss_type='div', neg_hype=100):
    assert mask.shape == attention_map.shape, ''
    batch_size, strlen, _ = mask.shape
    device = attention_map.device
    total_loss = torch.tensor(0.0, device=device)
    valid_rows = 0
    for i in range(batch_size):
        current_mask = mask[i]
        current_attention = attention_map[i]
        for j in range(strlen):
            current_row_mask = current_mask[j]
            current_row_attention = current_attention[j]
            if current_row_mask.sum() == 0:
                continue

            attention_masked_1 = current_row_attention[(current_row_mask == 1)]
            attention_masked_0 = current_row_attention[(current_row_mask == 0)]
            attention_masked_b1 = current_row_attention[(current_row_mask == -1)]
            
            if attention_masked_1.numel() == 0 or attention_masked_0.numel() == 0:
                continue
            avg_attention_1 = attention_masked_1.mean()
            avg_attention_0 = attention_masked_0.mean()
            ratio = avg_attention_1 / avg_attention_0
            if ratio < alpha:
                if loss_type == 'div':
                    constraint_loss = -torch.log(1+avg_attention_1)/torch.log(1+avg_attention_0)
                elif loss_type == 'div2':
                    constraint_loss = -torch.log(1+avg_attention_1/(1+avg_attention_0))
                elif loss_type == 'nll':
                    constraint_loss = - avg_attention_1/(avg_attention_1+avg_attention_0)
                else:
                    constraint_loss = torch.maximum(alpha - ratio, torch.tensor(0.0, device=device))
            else:
                constraint_loss = torch.tensor(0.0, device=device)
            
            neg1_loss = neg_hype * torch.sum(attention_masked_b1 ** 2)
            total_loss += neg1_loss
            total_loss += constraint_loss
            valid_rows += 1
            if print_detail:
                print(f"R: {ratio} neg: {neg1_loss}, con: {constraint_loss}")
    if valid_rows > 0:
        total_loss = total_loss / valid_rows
    return Amp * total_loss


def average_attention(attentions):
    avg_attention_layers = []
    for layer_attention in attentions:
        avg_attention_layers.append(layer_attention)
    avg_attention_all_layers = torch.stack(avg_attention_layers, dim=0)
    final_avg_attention = avg_attention_all_layers.mean(dim=0)
    return final_avg_attention

class FangzhengDataset(Dataset):
    def __init__(self, jsonl_path, tokenizer, max_length=512,return_origin=False,system_prompt=None,file_name='',question_label="",answer_label=''):
        self.data = []
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.plan_max_length = 200
        self.mask_token_id = 126336
        self.return_origin = return_origin
        self.system_prompt = system_prompt
        self.file_name = file_name
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for line in f:
                item = json.loads(line)
                self.data.append({
                    'question': item[question_label],
                    'answer': str(item[answer_label]),
                })

        self.output_demo = True
    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        import time
        item = self.data[idx]
        user_input = item['question']
        answer = item['answer']
        m = [{"role": "user", "content": user_input}]
        prompt = self.tokenizer.apply_chat_template(
            m,
            tokenize=False,
            add_generation_prompt=True
        )
        prompt_ids = self.tokenizer(
            prompt,
            return_tensors="pt",
        )["input_ids"].squeeze(0)

        answer = answer + "<|eot_id|>"
        answer_ids = self.tokenizer(
            answer,
            return_tensors="pt",
            add_special_tokens=False
        )["input_ids"].squeeze(0) 
        full_ids = torch.cat([prompt_ids, answer_ids], dim=0)
        seq_len = full_ids.shape[0]
        if seq_len < self.max_length:
            pad_len = self.max_length - seq_len
            full_ids = torch.cat([
                full_ids,
                torch.full((pad_len,), self.tokenizer.pad_token_id, dtype=torch.long)
            ])
        else:
            full_ids = full_ids[:self.max_length]
        if self.output_demo:
            print("===========DEMO==============")
            print(f"prompt:\n{prompt}")
            print(f"answer:\n{answer}")
            print(f"full_ids:\n{self.tokenizer.decode(full_ids, skip_special_tokens=True)}")
            print("=============================")
            self.output_demo=False
        labels = full_ids.clone()
        labels[:len(prompt_ids)] = -100
        attention_mask = None

        return {
            "input_ids": full_ids,
            "labels": labels,
            "attention_mask": attention_mask,
            "prompt_lengths": len(prompt_ids)
        }
    

class FangzhengDataset_Causal(Dataset):
    def __init__(self, jsonl_path, tokenizer, max_length=512,return_origin=False,system_prompt=None,file_name='sudoku',question_label='question',answer_label='solution',block="N"):
        self.data = []
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.plan_max_length = 200
        self.mask_token_id = 126336
        self.return_origin = return_origin
        self.system_prompt = system_prompt
        self.file_name = file_name
        self.sudoku = self.get_sudoku_dependencies()
        self.block = block
        if 'sudoku' in self.file_name:
            with open(jsonl_path, 'r', encoding='utf-8') as f:
                for line in f:
                    item = json.loads(line)
                    self.data.append({
                        'question': item['problem'],
                        'answer': item[answer_label],
                        'important': "",
                    })
        elif 's1k' in self.file_name: 
            with open(jsonl_path, 'r', encoding='utf-8') as f:
                for line in f:
                    item = json.loads(line)
                    self.data.append({
                        'question': item['problem'],
                        'answer': item["solution"],
                        'important': item["important"],
                    })       
        else:
            with open(jsonl_path, 'r', encoding='utf-8') as f:
                for line in f:
                    item = json.loads(line)
                    if "unrelated" in item.keys():
                        self.data.append({
                            'question': item[question_label],
                            'answer': str(item[answer_label]),
                            'important': item['important'],
                            'unrelated': item['unrelated']
                        })
                    else:
                        self.data.append({
                            'question': item[question_label],
                            'answer': str(item[answer_label]),
                            'important': item['important'],
                        })
        self.output_demo = True


    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        import time
        # s = time.time()
        item = self.data[idx]
        user_input = item['question']
        answer = item['answer']
        important = item['important']
        unrelated = item['unrelated'] if 'unrelated' in item.keys() else None

        m = [{"role": "user", "content": user_input}]
        prompt = self.tokenizer.apply_chat_template(
            m,
            tokenize=False,
            add_generation_prompt=True
        )
        prompt_ids = self.tokenizer(
            prompt,
            return_tensors="pt",
        )["input_ids"].squeeze(0)  # (L1,)

        answer = answer + "<|eot_id|>"
        answer_ids = self.tokenizer(
            answer,
            return_tensors="pt",
            add_special_tokens=False
        )["input_ids"].squeeze(0)  # (L3,)
        full_ids = torch.cat([prompt_ids, answer_ids], dim=0)  # (L,)
        seq_len = full_ids.shape[0]
        if seq_len < self.max_length:
            pad_len = self.max_length - seq_len
            full_ids = torch.cat([
                full_ids,
                torch.full((pad_len,), self.tokenizer.pad_token_id, dtype=torch.long)
            ])
        else:
            full_ids = full_ids[:self.max_length]
        if self.output_demo:
            print("===========DEMO==============")
            print(f"prompt:\n{prompt}")
            print(f"answer:\n{answer}")
            print(f"full_ids:\n{self.tokenizer.decode(full_ids, skip_special_tokens=True)}")
            print("=============================")
            self.output_demo=False
        labels = full_ids.clone()
        labels[:len(prompt_ids)] = -100
        attention_mask = None
        causal_mask = self.Text2Mask(self.tokenizer, full_ids, important, prompt, answer, unrelated)
        return {
            "input_ids": full_ids,
            "labels": labels,
            "attention_mask": attention_mask,
            "causal_mask": causal_mask
        }
    
    def find_previous_char(self,answer_text, sent_text):
        start_index = answer_text.find(sent_text)
        if start_index > 0:
            return answer_text[start_index - 1]
        else:
            return None
        
    def deal_pre(self,full_str,sub_str):
        answer_text = full_str
        sent_text = sub_str
        pre_ch = self.find_previous_char(answer_text,sent_text)
        if not pre_ch:
            sent_token_ids = self.tokenizer(sent_text,return_tensors='pt', add_special_tokens=False)["input_ids"][0]
        elif pre_ch==" ":
            sent_token_ids = self.tokenizer(" "+sent_text,return_tensors='pt', add_special_tokens=False)["input_ids"][0]
        else:
            sent_token_ids = self.tokenizer(sent_text,return_tensors='pt', add_special_tokens=False)["input_ids"][0]
        return sent_token_ids
    
    def find_sublist(self, tensor, sublist):
        sublist_len = len(sublist)
        match_indices = []
        for i in range(tensor.size(0) - sublist_len + 1):
            if 's1k' in self.file_name and torch.equal(tensor[i:i + sublist_len-1], sublist[:-1]):
                match_indices.append(i)
            elif torch.equal(tensor[i:i + sublist_len], sublist):
                match_indices.append(i)
        return match_indices

    def get_sudoku_dependencies(self):
        deps = []
        for pos in range(16):
            row = pos // 4
            col = pos % 4
            row_pos = [row*4 + c for c in range(4)]
            col_pos = [r*4 + col for r in range(4)]
            box_row, box_col = row//2, col//2
            box_pos = []
            for r in range(box_row*2, box_row*2 + 2):
                for c in range(box_col*2, box_col*2 + 2):
                    box_pos.append(r*4 + c)
            dep = sorted(set(row_pos + col_pos + box_pos))
            deps.append(dep)
        return deps

    def Text2Mask(self, tokenizer, full_ids, important, prompt, answer, unrelated=None):
        import torch
        total_len = full_ids.shape[0]
        mask = torch.zeros((total_len, total_len), dtype=torch.int8)
        if 'sudoku' in self.file_name:
            v_ids = self.tokenizer("Question: ",return_tensors='pt', add_special_tokens=False)["input_ids"][0] 
            k_ids = self.tokenizer(" answer is ",return_tensors='pt', add_special_tokens=False)["input_ids"][0]
            k_starts = self.find_sublist(full_ids, k_ids)[0] + 3
            v_starts = self.find_sublist(full_ids, v_ids)[0] + 3
            for kind in range(16):
                for vind in self.sudoku[kind]:
                    mask[k_starts + kind, v_starts + vind] = 1
                    mask[k_starts + kind, k_starts + vind] = 1
            return mask

        for k in important.keys():
            v_list = important[k]
            k_ids = self.deal_pre(prompt + answer, k)
            k_starts = self.find_sublist(full_ids, k_ids)
            for v in v_list:
                v_ids = self.deal_pre(prompt + answer, v)
                v_starts =  self.find_sublist(full_ids, v_ids)
                for k_s in k_starts:
                    for v_s in v_starts:
                        mask[k_s: k_s + len(k_ids),v_s: v_s + len(v_ids)] = 1
                        if 's1k' in self.file_name:
                            x1, x2 = k_s, k_s + len(k_ids)
                            y1, y2 = v_s, v_s + len(v_ids)
                            overlap_x = not (x2 <= y1 or y2 <= x1)
                            overlap_y = not (y2 <= x1 or x2 <= y1)
                            if not (overlap_x and overlap_y):
                                mask[y1:y2, x1:x2] = -1
        
        if unrelated:
            for k in unrelated.keys():
                v_list = unrelated[k]
                k_ids = self.deal_pre(prompt + answer, k)
                k_starts = self.find_sublist(full_ids, k_ids)
                for v in v_list:
                    v_ids = self.deal_pre(prompt + answer, v)
                    v_starts =  self.find_sublist(full_ids, v_ids)
                    for k_s in k_starts:
                        for v_s in v_starts:
                            mask[k_s: k_s + len(k_ids),v_s: v_s + len(v_ids)] = -1
        if 's1k' in self.file_name and self.block=="T":
            sep_ids = tokenizer('\n\n', add_special_tokens=False)["input_ids"]
            full_list = full_ids.tolist()
            sep_positions = []
            i = 0
            while i <= len(full_list) - len(sep_ids):
                if full_list[i:i + len(sep_ids)] == sep_ids:
                    sep_positions.append(i + len(sep_ids))
                    i += len(sep_ids)
                else:
                    i += 1
            total_len = len(full_list)
            sep_positions.append(total_len)
            prev = 0
            for curr in sep_positions:
                mask[prev:curr, curr:] = -1
                prev = curr
        return mask