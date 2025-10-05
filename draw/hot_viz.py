import torch
from transformers import AutoTokenizer, AutoModel
import json
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from causal_llada_util import average_attention
import os

seed = 42
torch.manual_seed(seed)
np.random.seed(seed)

if torch.cuda.is_available():
    num_gpus = torch.cuda.device_count()
    devices = [torch.device(f"cuda:{i}") for i in range(num_gpus)]
else:
    devices = [torch.device("cpu")]

sns.set_style("white")
plt.rcParams['font.size'] = 10
plt.rcParams['font.family'] = 'sans-serif'

class MultiModelAttentionVisualizer:
    def __init__(self, model_paths, test_file):
        self.test_file = test_file
        self.models = {}
        self.tokenizers = {}
        self.model_devices = {} 

        if isinstance(model_paths, list):
            model_paths = {f"Model_{i}": path for i, path in enumerate(model_paths)}

        self.model_names = list(model_paths.keys())

        for idx, (name, path) in enumerate(model_paths.items()):
            device_idx = idx % len(devices)
            target_device = devices[device_idx]

            print(f"Loading {name} from: {path} -> {target_device}")
            self.tokenizers[name] = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
            self.models[name] = AutoModel.from_pretrained(path, trust_remote_code=True, torch_dtype=torch.bfloat16)
            self.models[name].to(target_device) 
            self.models[name].eval()
            self.model_devices[name] = target_device 

        with open(test_file, 'r') as f:
            self.data = json.load(f)
        print(f"Loaded {len(self.data)} test samples")
    
    def get_sample(self, sample_index=0):
        if sample_index >= len(self.data):
            raise ValueError(f"Sample index {sample_index} is out of range")
        
        sample = self.data[sample_index]
        golden_answer = sample.get("task1_ground_truth", sample.get("output", ""))
        return sample["prompt_input"], golden_answer
    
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
    
    def compute_model_attention(self, model_name, input_text):
        model = self.models[model_name]
        tokenizer = self.tokenizers[model_name]
        model_device = self.model_devices[model_name]

        num_append = 8
        input_ids_with_mask = self.add_mask_token(input_text, tokenizer, num_append, model_device)

        with torch.no_grad():
            outputs = model(input_ids=input_ids_with_mask, output_attentions=True)
        
        logits = outputs.logits

        last_n_logits = logits[0, -num_append:]
        predicted_token_ids = torch.argmax(last_n_logits, dim=-1)

        print(f"predictied token IDs: {predicted_token_ids}")

        predicted_text = tokenizer.decode(predicted_token_ids, skip_special_tokens=True)
        print(f"text decoded: '{predicted_text}'")

        full_predicted_ids = torch.argmax(logits[0], dim=-1)
        full_text = tokenizer.decode(full_predicted_ids, skip_special_tokens=True)
        print(f"full text decoded: {full_text}")

        tokens = tokenizer.convert_ids_to_tokens(input_ids_with_mask[0])

        tokens[-num_append] = "[MASK]"

        avg_attention_tensor = average_attention(outputs.attentions)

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
            raise ValueError(f"Unexpected shape: {avg_attention_tensor.shape}")

        return tokens, avg_attention, predicted_text, num_append
    
    def clean_token(self, token):
        if token and len(token) > 0 and ord(token[0]) == 288:
            return token[1:] if len(token) > 1 else ''
        return token

    def find_display_range(self, tokens):
        clean_tokens = [self.clean_token(t).lower() for t in tokens]

        start_idx = 0
        for i, token in enumerate(clean_tokens):
            if 'cancer' in token:
                start_idx = i + 1
                if start_idx < len(clean_tokens) and ('.' in clean_tokens[start_idx] or ':' in clean_tokens[start_idx]):
                    start_idx += 1
                break

        end_idx = len(tokens)
        for i, token in enumerate(clean_tokens):
            if 'answer' in token:
                end_idx = i
                break

        return start_idx, end_idx
    
    def visualize_four_models(self, sample_index=0):
        input_text, golden_answer = self.get_sample(sample_index)
        
        fig, axes = plt.subplots(4, 1, figsize=(24, 8), gridspec_kw={'height_ratios': [1, 1, 1, 1]})

        model_results = {}

        
        for idx, model_name in enumerate(self.model_names[:4]): 
            
            try:
                tokens, avg_attention, predicted_answer, num_append = self.compute_model_attention(
                    model_name, input_text
                )

                is_correct = golden_answer.strip().lower() == predicted_answer.strip().lower()

                print(f"\n predicted answer: 【{predicted_answer.strip()}】")
                print(f"  golden label: 【{golden_answer.strip()}】")
                if is_correct:
                    print(f"correct!")
                else:
                    print(f"wrong!")

                model_results[model_name] = {
                    'predicted': predicted_answer.strip(),
                    'is_correct': is_correct
                }

                start_idx, end_idx = self.find_display_range(tokens)

                first_mask_row_idx = -num_append 
                mask_row_attention = avg_attention[first_mask_row_idx:first_mask_row_idx+1, start_idx:end_idx] 

                col_tokens = tokens[start_idx:end_idx]
                row_tokens = [tokens[first_mask_row_idx]] 

                col_tokens_clean = [self.clean_token(t) for t in col_tokens]
                row_tokens_clean = [self.clean_token(t) for t in row_tokens]

                ax = axes[idx]
                im = ax.imshow(mask_row_attention, cmap='Blues', aspect='auto', vmin=0)

                ax.set_xticks(np.arange(len(col_tokens_clean)))  
                ax.set_xticklabels(col_tokens_clean, rotation=90, ha='right', fontsize=10)  
                ax.set_yticks(range(len(row_tokens_clean)))
                ax.set_yticklabels(row_tokens_clean, fontsize=12) 

                ax.xaxis.set_tick_params(which='both', labelbottom=True)

                ax.set_title(model_name, fontsize=12, fontweight='bold')

                plt.colorbar(im, ax=ax, fraction=0.02, pad=0.02)
                
            except Exception as e:
                print(f"Error processing {model_name}: {e}")
                ax = axes[idx]
                ax.text(0.5, 0.5, f"Error processing {model_name}", 
                       ha='center', va='center', fontsize=12)
                ax.set_title(f"{model_name} - Error", fontsize=12)
                model_results[model_name] = {
                    'predicted': 'ERROR',
                    'is_correct': False
                }

        plt.tight_layout()

        os.makedirs("attention_plots", exist_ok=True)
        save_path = f"attention_plots/ood_four_models_sample_{sample_index}.png"
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"\n hot pic is saved to : {save_path}")


        for idx, model_name in enumerate(self.model_names[:4], 1):
            if model_name in model_results:
                result = model_results[model_name]
                status = "correct" if result['is_correct'] else "wrong"
                print(f"{idx}. {model_name:<22} 【{result['predicted']:<12}】 {status:<10}")
        
        print(f"{'='*80}")

        correct_count = sum(1 for r in model_results.values() if r['is_correct'])
        total_count = len(model_results)
        accuracy = (correct_count / total_count * 100) if total_count > 0 else 0
        
        
        return model_results

def main():
    model_paths = {
        "Attention Visualization of LLaDA-8B-Instruct (SFT)": '',
        "Weighted Attention Visualization of LLaDA-8B-Instruct (SFT)": '',
        "Attention Visualization of C$^{2}$DLM": '',
        "Weighted Attention Visualization of C$^{2}$DLM": '',
    }
    
    if len(model_paths) < 4:
        existing_paths = list(model_paths.values())
        for i in range(len(model_paths), 4):
            model_paths[f"Model_{i+1}"] = existing_paths[i % len(existing_paths)]
    
    test_file = ''

    visualizer = MultiModelAttentionVisualizer(model_paths, test_file)

    sample_indices = [] 
    
    all_results = {}
    for sample_idx in sample_indices:
        try:
            results = visualizer.visualize_four_models(sample_idx)
            all_results[sample_idx] = results
        except Exception as e:
            print(f"Error processing sample {sample_idx}: {e}")
            import traceback
            traceback.print_exc()

    if all_results:

        
        model_stats = {}
        for model_name in visualizer.model_names[:4]:
            model_stats[model_name] = {'correct': 0, 'total': 0}
        
        for sample_results in all_results.values():
            for model_name, result in sample_results.items():
                model_stats[model_name]['total'] += 1
                if result['is_correct']:
                    model_stats[model_name]['correct'] += 1

        for idx, (model_name, stats) in enumerate(model_stats.items(), 1):
            if stats['total'] > 0:
                acc = stats['correct'] / stats['total'] * 100
                print(f"{idx}. {model_name:<22} {stats['correct']}/{stats['total']:<13} {acc:.1f}%")

        total_correct = sum(s['correct'] for s in model_stats.values())
        total_predictions = sum(s['total'] for s in model_stats.values())
        if total_predictions > 0:
            overall_acc = total_correct / total_predictions * 100
        

if __name__ == "__main__":
    main()