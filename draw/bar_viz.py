import torch
from transformers import AutoTokenizer, AutoModel
import json
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from causal_llada_util import average_attention
import os
import re


seed = 42
torch.manual_seed(seed)
np.random.seed(seed)

if torch.cuda.is_available():
    num_gpus = torch.cuda.device_count()
    devices = [torch.device(f"cuda:{i}") for i in range(num_gpus)]
else:
    devices = [torch.device("cpu")]




sns.set_style("white")
plt.rcParams['font.size'] = 11
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['figure.facecolor'] = 'white'

class MultiModelAttentionComparison:
    def __init__(self, model_configs, test_file):
        self.model_configs = model_configs
        self.test_file = test_file
        self.models = []
        self.tokenizers = []
        self.model_devices = []


        for idx, config in enumerate(model_configs):
            device_idx = idx % len(devices)
            target_device = devices[device_idx]

            print(f"Loading model: {config['name']}")
            print(f"  Path: {config['path']}")
            print(f"  Device: {target_device}")
            tokenizer = AutoTokenizer.from_pretrained(config['path'], trust_remote_code=True)
            model = AutoModel.from_pretrained(config['path'], trust_remote_code=True, torch_dtype=torch.bfloat16)
            model.to(target_device)
            model.eval()
            self.tokenizers.append(tokenizer)
            self.models.append(model)
            self.model_devices.append(target_device)
            print(f"Model {config['name']} loaded successfully\n")
        
        with open(test_file, 'r') as f:
            self.data = json.load(f)
        print(f"Loaded {len(self.data)} test samples\n")
    
    def get_sample(self, sample_index=0):
        if sample_index >= len(self.data):
            raise ValueError(f"Sample index {sample_index} is out of range")

        sample = self.data[sample_index]
        return sample["prompt_input"], sample.get("output", "") if "output" in sample else sample.get("task1_ground_truth", "")
    
    def add_mask_token(self, input_text, tokenizer, num_append=8, device=None):
        inputs = tokenizer(input_text, return_tensors="pt")
        input_ids = inputs["input_ids"]

        mask_token_id = self._get_mask_token_id(tokenizer)

        if device is None:
            device = input_ids.device
        mask_tokens = torch.tensor([[mask_token_id] * num_append], dtype=input_ids.dtype, device=device)
        input_ids = input_ids.to(device)
        masked_input_ids = torch.cat([input_ids, mask_tokens], dim=1)

        return masked_input_ids
    
    def _get_mask_token_id(self, tokenizer):
        if hasattr(tokenizer, 'mask_token') and tokenizer.mask_token is not None:
            return tokenizer.mask_token_id
        return tokenizer.mask_token_id if tokenizer.mask_token_id is not None else 126336
    
    def compute_masked_attention(self, input_text, model, tokenizer, device):
        num_append = 8
        input_ids_with_mask = self.add_mask_token(input_text, tokenizer, num_append, device)

        with torch.no_grad():
            outputs = model(input_ids=input_ids_with_mask, output_attentions=True)

        logits = outputs.logits

        last_n_logits = logits[0, -num_append:]
        predicted_token_ids = torch.argmax(last_n_logits, dim=-1)

        print(f"predicted token IDs: {predicted_token_ids}")

        predicted_text = tokenizer.decode(predicted_token_ids, skip_special_tokens=True)
        print(f"text decoded: '{predicted_text}'")

        full_predicted_ids = torch.argmax(logits[0], dim=-1)
        full_text = tokenizer.decode(full_predicted_ids, skip_special_tokens=True)
        print(f"full text decoded: {full_text}")

        tokens = tokenizer.convert_ids_to_tokens(input_ids_with_mask[0])
        tokens[-num_append] = "[MASK]"

        return outputs.attentions, tokens, predicted_text, num_append
    
    def compute_average_attention(self, attentions):
        avg_attention_tensor = average_attention(attentions)
        
        if len(avg_attention_tensor.shape) == 4:
            avg_attention = avg_attention_tensor[0].mean(dim=0).cpu().float().numpy()
        elif len(avg_attention_tensor.shape) == 3:
            if avg_attention_tensor.shape[0] == 1:
                avg_attention = avg_attention_tensor[0].cpu().float().numpy()
            else:
                avg_attention = avg_attention_tensor.mean(dim=0).cpu().float().numpy()
        elif len(avg_attention_tensor.shape) == 2:
            avg_attention = avg_attention_tensor.cpu().float().numpy()
        else:
            raise ValueError(f"Unexpected average attention shape: {avg_attention_tensor.shape}")
        
        return avg_attention
    
    def clean_token(self, token):
        if token and len(token) > 0 and ord(token[0]) == 288:
            return token[1:] if len(token) > 1 else ''
        return token
    
    def parse_attribute_groups(self, input_text, tokens, mask_attention):
        attribute_values = {}

        clean_tokens = [self.clean_token(t) for t in tokens]
        
        predict_end = input_text.find("cancer.") 
        if predict_end == -1:
            predict_end = input_text.find("disease.")
        if predict_end == -1:
            predict_end = input_text.find("outcome.")
        
        if predict_end != -1:
            attr_text = input_text[predict_end + 8:]
            answer_pos = attr_text.find("Answer:")
            if answer_pos != -1:
                attr_text = attr_text[:answer_pos]
            
            pattern = r'([A-Za-z][^:,]*?):\s*(\d+)'
            matches = re.findall(pattern, attr_text)

            matches = [(name.strip(), value.strip()) for name, value in matches]
            
            for attr_name, value_str in matches:
                attr_name = attr_name.strip()
                value = int(value_str)

                attr_words = attr_name.lower().split()
                best_position = -1

                for i in range(len(clean_tokens) - 1):
                    token_lower = clean_tokens[i].lower()
                    if any(word in token_lower for word in attr_words):
                        for j in range(i, min(i + 10, len(clean_tokens))):
                            if clean_tokens[j] == str(value):
                                best_position = j
                                break
                            elif str(value) in clean_tokens[j]:
                                best_position = j
                                break
                            elif len(str(value)) == 2 and j + 1 < len(clean_tokens):
                                if clean_tokens[j] == str(value)[0] and clean_tokens[j+1] == str(value)[1]:
                                    best_position = j  
                                    break
                        if best_position != -1:
                            break

                if best_position == -1:
                    used_positions = set(v['token_position'] for v in attribute_values.values())

                    for i, token in enumerate(clean_tokens):
                        if (token == str(value) or str(value) in token) and i not in used_positions:
                            if i > len(clean_tokens) * 0.3:
                                best_position = i
                                break

                if best_position != -1:
                    attribute_values[attr_name] = {
                        'value': value,
                        'attention': float(mask_attention[best_position]),
                        'token_position': best_position,
                        'token': clean_tokens[best_position]
                    }
                else:
                    print(f"no corresponding tokens!!")
        
        return attribute_values
    
    def compute_model_attention(self, input_text, model_idx):
        model = self.models[model_idx]
        tokenizer = self.tokenizers[model_idx]
        device = self.model_devices[model_idx]
        model_name = self.model_configs[model_idx]['name']

        print(f"  Processing {model_name}...")

        attentions, tokens, predicted, num_append = self.compute_masked_attention(input_text, model, tokenizer, device)

        full_attn = self.compute_average_attention(attentions)

        first_mask_idx = -num_append
        mask_attention = full_attn[first_mask_idx, :]

        attribute_values = self.parse_attribute_groups(input_text, tokens, mask_attention)

        return attribute_values, predicted
    
    def create_multi_model_comparison(self, all_model_results, sample_index=0, figsize=(14, 16)):
        num_models = len(all_model_results)
        
        fig, axes = plt.subplots(num_models, 1, figsize=figsize)
        if num_models == 1:
            axes = [axes]

        all_attributes = set()
        for result in all_model_results:
            if result['attributes']:
                all_attributes.update(result['attributes'].keys())
        all_attributes = sorted(list(all_attributes))
        
        if not all_attributes:
            print("Warning: No attributes found in any model")
            return None

        for idx, (ax, result) in enumerate(zip(axes, all_model_results)):
            model_name = result['model_name']
            attribute_values = result['attributes']
            predicted = result['predicted']
            is_correct = result['is_correct']

            attentions = []
            values = []
            colors = []
            
            for attr in all_attributes:
                if attr in attribute_values:
                    attentions.append(attribute_values[attr]['attention'])
                    values.append(attribute_values[attr]['value'])
                    colors.append('#2ecc71')  
                else:
                    attentions.append(0)  
                    values.append(0)
                    colors.append('#ecf0f1') 

            bars = ax.bar(range(len(all_attributes)), attentions, width=0.4,
                          color=colors, edgecolor='black', linewidth=1.0, alpha=0.8)

            for i, (bar, val, att) in enumerate(zip(bars, values, attentions)):
                if att > 0:
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height,
                           f'{att:.3f}\n({val})',
                           ha='center', va='bottom', fontsize=8)

            ax.set_xticks(range(len(all_attributes)))
            ax.set_xticklabels(all_attributes, rotation=0, ha='center', fontsize=11)

            ax.set_title(model_name, fontsize=11, fontweight='bold')

            ax.set_ylabel('Attention Weight', fontsize=10)

            ax.grid(True, alpha=0.3, linestyle='--', axis='y')

            if attentions and any(a > 0 for a in attentions):
                non_zero_attentions = [a for a in attentions if a > 0]
                mean_attention = np.mean(non_zero_attentions)
                ax.axhline(y=mean_attention, color='red', linestyle='--', 
                          alpha=0.5, linewidth=1)

            if attentions and any(a > 0 for a in attentions):
                max_att = max(a for a in attentions if a > 0)
                ax.set_ylim([0, max_att * 1.15])
            else:
                ax.set_ylim([0, 1])

        axes[-1].set_xlabel('Attributes', fontsize=11)

        plt.tight_layout()
        
        os.makedirs("multi_model_comparisons", exist_ok=True)
        save_path = f"multi_model_comparisons/ood_comparison_sample_{sample_index}.png"
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"\n Multi-model comparison saved to: {save_path}")
        return save_path
    
    def run_comparison(self, sample_index=0):
        print(f"\n{'='*60}")
        print(f"MULTI-MODEL COMPARISON - Sample {sample_index}")
        print(f"{'='*60}\n")

        input_text, golden_answer = self.get_sample(sample_index)
        print(f"Input: {input_text[:150]}...")
        print(f"Target: {golden_answer.strip()}\n")
        
        print("Processing models:")
        all_model_results = []
        
        for idx, config in enumerate(self.model_configs):
            model_name = config['name']

            attribute_values, predicted = self.compute_model_attention(input_text, idx)

            is_correct = golden_answer.strip().lower() == predicted.strip().lower()

            all_model_results.append({
                'model_name': model_name,
                'attributes': attribute_values,
                'predicted': predicted,
                'is_correct': is_correct
            })
            
            print(f"    {model_name}: Predicted '{predicted.strip()}' - {'✓ Correct' if is_correct else '✗ Wrong'}")

        print("\nCreating comparison visualization...")
        plot_path = self.create_multi_model_comparison(all_model_results, sample_index)

        print(f"\n{'='*60}")
        print("COMPARISON SUMMARY")
        print(f"{'='*60}")

        correct_count = sum(1 for r in all_model_results if r['is_correct'])
        print(f"Correct predictions: {correct_count}/{len(all_model_results)}")

        print("\nAttention Distribution Comparison:")

        all_attrs = set()
        for result in all_model_results:
            if result['attributes']:
                all_attrs.update(result['attributes'].keys())
        
        for attr in sorted(all_attrs):
            print(f"\n  {attr}:")
            for result in all_model_results:
                if attr in result['attributes']:
                    att = result['attributes'][attr]['attention']
                    val = result['attributes'][attr]['value']
                    print(f"    {result['model_name']:20s}: {att:.6f} (value={val})")
                else:
                    print(f"    {result['model_name']:20s}: N/A")
        
        print(f"\n{'='*60}\n")
        
        return all_model_results

def main():
    model_configs = [
        {
            'name': "Attention Visualization of LLaDA-8B-Instruct (SFT)",
            'path': ''
        },
        {
            'name': "Weighted Attention Visualization of LLaDA-8B-Instruct (SFT)",
            'path': ''
        },
        {
            'name': "Attention Visualization of C$^{2}$DLM",
            'path': ''
        },
        {
            'name': "Weighted Attention Visualization of C$^{2}$DLM",
            'path': ''
        }
    ]
    
    test_file = ''

    comparator = MultiModelAttentionComparison(model_configs, test_file)

    sample_indices = []  
    
    for sample_idx in sample_indices:
        try:
            results = comparator.run_comparison(sample_idx)
            
        except Exception as e:
            print(f" Error processing sample {sample_idx}: {e}")
            import traceback
            traceback.print_exc()
    
    print("\nMulti-model comparison completed!")

if __name__ == "__main__":
    main()