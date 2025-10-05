import torch
from transformers import AutoTokenizer, AutoModel
import json
from causal_llada_util import FangzhengDataset, FangzhengDataset_Causal,mask_answer_tokens, average_attention, compute_attention_constraint_loss_batch,diffusion_loss_tokenwise
from peft import LoraConfig, get_peft_model, TaskType
import torch
from torch.utils.data import DataLoader
import torch.nn.functional as F
import os
import wandb
import torch
import tqdm
from torch.optim import AdamW
from accelerate import Accelerator
from transformers import get_scheduler  
seed = 42

import random
random.seed(seed)
import numpy as np

np.random.seed(seed)

torch.manual_seed(seed)

torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed) 



def amp_schedule(epoch, total_epochs, max_value, min_value=0.1, warmup_ratio=0.3, cooldown_ratio=0.7):
    if epoch < total_epochs * warmup_ratio:
        value = max_value * (epoch / (total_epochs * warmup_ratio))
    elif epoch < total_epochs * (warmup_ratio + cooldown_ratio):
        value = max_value * (1 - (epoch - total_epochs * warmup_ratio) / (total_epochs * cooldown_ratio))
    else:
        value = 0.0
    return max(value, min_value)
    
def sft_train_loop_llada(
    model,
    tokenizer,
    train_dataloader,
    optimizer,
    device,
    epochs=3,
    mask_token_id=126336,
    grad_accum_steps=8,
    log_steps=10,
    save_dir="",
    project="",
    run_name=""
):
    if model.local_rank == 0:
        os.makedirs(save_dir, exist_ok=True)
        import swanlab
        print("init swanlab")
        swanlab.init(
            project="",
            config={
                "learning_rate": args.lr,
                "architecture": "",
                "dataset": "",
                "epochs": args.epoch
            }
        )
    model.train()
    step = 0
    for epoch in range(epochs):
        total_loss = 0
        epoch_loss = 0
        num_logs = 0
        pbar = tqdm.tqdm(train_dataloader, desc=f"Epoch {epoch+1}/{epochs}",disable=model.local_rank != 0)
        for batch_idx, batch in enumerate(pbar):
            with accelerator.accumulate(model):
                input_ids = batch['input_ids']       
                labels = batch['labels']            
                causal_mask = batch['causal_mask']            
                batch_size, seq_len = input_ids.size()
                t = torch.rand(batch_size, 1, device=input_ids.device)
                masked_input_ids = []
                masked_labels = []
                for i in range(batch_size):
                    masked_ids, new_lbls = mask_answer_tokens(
                        input_ids[i], labels[i], t[i].item(), mask_token_id
                    )
                    masked_input_ids.append(masked_ids.unsqueeze(0))
                    masked_labels.append(new_lbls.unsqueeze(0))

                masked_input_ids = torch.cat(masked_input_ids, dim=0)  
                masked_labels = torch.cat(masked_labels, dim=0)        

                model_output = model(input_ids=masked_input_ids, output_attentions=True)
                logits = model_output.logits
                loss = diffusion_loss_tokenwise(
                    logits=logits,
                    labels=masked_labels,
                    t=t,

                )

                avg_attn = average_attention(model_output.attentions)
                attn_loss = compute_attention_constraint_loss_batch(causal_mask, avg_attn, args.alpha,print_detail=False,loss_type='nll',Amp=amp_schedule(epoch,epochs,args.amp_max,args.amp_min,0.1,0.9),neg_hype=10)
                loss += attn_loss

                accelerator.backward(loss)
                accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()


                epoch_loss += loss.item()
                total_loss += loss.item()
                if (step + 1) % log_steps == 0 and model.local_rank == 0:
                    pbar.set_postfix({"loss": epoch_loss/log_steps})
                    swanlab.log({"attn_loss": attn_loss.item(), "step": step})
                    swanlab.log({"train/loss": epoch_loss/log_steps, "step": step})
                    swanlab.log({"scheduler": scheduler.get_last_lr()[0]})
                    epoch_loss = 0
                    num_logs += 1
                step += 1
        if model.local_rank == 0:
            avg_epoch_loss = total_loss / (num_logs * log_steps if num_logs > 0 else 1)
            swanlab.log({"epoch/loss": avg_epoch_loss, "epoch": epoch + 1})
            print(f"Epoch {epoch+1+args.start_epoch}/{epochs} finished. Avg Loss: {avg_epoch_loss:.4f}")
            epoch_dir = os.path.join(save_dir, f"{args.taskname}/{args.lora}_epoch_{args.lr}_{epoch+1+args.start_epoch}_LLaDA-8B-Instruct")
            os.makedirs(epoch_dir, exist_ok=True)
            unwrapped_model = accelerator.unwrap_model(model)
            unwrapped_model.save_pretrained(
                epoch_dir,
                is_main_process=accelerator.is_main_process,
                save_function=accelerator.save,
            )
            tokenizer.save_pretrained(epoch_dir)
            print(f"Model saved to {epoch_dir}")