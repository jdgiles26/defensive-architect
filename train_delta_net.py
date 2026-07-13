"""
DeltaNet-Aware Training Script for Qwen 3.6-35B-A3B

This script handles the unique requirements of fine-tuning models with
Gated DeltaNet architecture, avoiding NaN loss issues."""

import os
import json
import torch
from pathlib import Path
from typing import Optional

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from peft import LoraConfig, get_peft_model, TaskType
from datasets import Dataset


class DeltaNetTrainer:
    """Trainer configured for DeltaNet architecture models."""
    
    def __init__(
        self,
        model_name: str,
        output_dir: str,
        dataset_path: str,
        r: int = 16,
        lora_alpha: int = 32,
    ):
        self.model_name = model_name
        self.output_dir = output_dir
        self.dataset_path = dataset_path
        self.r = r
        self.lora_alpha = lora_alpha
        
        # DeltaNet-specific target modules
        self.target_modules = [
            # Linear attention layers (essential for DeltaNet)
            "linear_attn.in_proj_qkv",
            "linear_attn.in_proj_z",
            "linear_attn.out_proj",
            
            # MoE routing
            "wg",
            
            # Standard attention
            "q_proj", "k_proj", "v_proj", "o_proj",
        ]
        
        self.model = None
        self.tokenizer = None
        self.dataset = None
    
    def load_model_and_tokenizer(self) -> None:
        """Load model and tokenizer with DeltaNet-aware settings."""
        print(f"Loading model: {self.model_name}")
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=True,
            padding_side="right"
        )
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Load model with memory-efficient settings
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,  # bf16 for DeltaNet stability
            device_map="auto",
            attn_implementation="flash_attention_2" if self._has_flash_attn() else "sdpa",
        )
        
        print(f"Model loaded successfully")
    
    def apply_lora(self) -> None:
        """Apply LoRA adapters with DeltaNet targets."""
        print("Applying LoRA adapters...")
        
        peft_config = LoraConfig(
            r=self.r,
            lora_alpha=self.lora_alpha,
            target_modules=self.target_modules,
            lora_dropout=0.05,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )
        
        self.model = get_peft_model(self.model, peft_config)
        self.model.print_trainable_parameters()
    
    def load_dataset(self) -> None:
        """Load and prepare dataset."""
        print(f"Loading dataset: {self.dataset_path}")
        
        # Load JSONL dataset
        data = []
        with open(self.dataset_path, "r") as f:
            for line in f:
                data.append(json.loads(line))
        
        self.dataset = Dataset.from_list(data)
        print(f"Dataset loaded: {len(self.dataset)} examples")
    
    def preprocess_dataset(self, max_length: int = 4096) -> None:
        """Preprocess dataset for training."""
        print(f"Preprocessing dataset (max_length={max_length})...")
        
        def tokenize_function(examples):
            # Format messages into text
            texts = []
            for item in examples["messages"]:
                if isinstance(item, list):
                    # Already formatted messages
                    text = self.tokenizer.apply_chat_template(item, tokenize=False)
                else:
                    text = item
                texts.append(text)
            
            # Tokenize
            tokenized = self.tokenizer(
                texts,
                truncation=True,
                max_length=max_length,
                padding="max_length"
            )
            
            tokenized["labels"] = tokenized["input_ids"].copy()
            return tokenized
        
        tokenized_dataset = self.dataset.map(
            tokenize_function,
            batched=True,
            remove_columns=[col for col in self.dataset.column_names if col != "messages"]
        )
        
        self.dataset = tokenized_dataset
        print(f"Dataset preprocessed")
    
    def create_training_arguments(self) -> TrainingArguments:
        """Create training arguments optimized for DeltaNet."""
        return TrainingArguments(
            output_dir=self.output_dir,
            
            # Batch size settings
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=16,  # Effective batch size = 16
            
            # Learning rate
            learning_rate=2e-4,
            warmup_ratio=0.1,
            lr_scheduler_type="cosine",
            
            # Optimization
            weight_decay=0.01,
            max_grad_norm=1.0,
            
            # Precision - CRITICAL for DeltaNet
            fp16=False,
            bf16=True,  # Use bf16 to avoid NaN loss
            tf32=True,
            
            # Checkpointing
            num_train_epochs=1,
            save_steps=100,
            save_total_limit=3,
            
            # Logging
            logging_steps=10,
            
            # Advanced
            gradient_checkpointing=True,
            optim="adamw_torch",
            
            # Misc
            report_to="none",  # Set to "wandb" for weights & biases
            disable_tqdm=False,
        )
    
    def train(self) -> None:
        """Run training."""
        print("\n" + "="*60)
        print("Starting DeltaNet-aware training")
        print("="*60)
        
        # Setup
        self.load_model_and_tokenizer()
        self.apply_lora()
        self.load_dataset()
        self.preprocess_dataset()
        
        # Create trainer
        training_args = self.create_training_arguments()
        
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False,
        )
        
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=self.dataset,
            data_collator=data_collator,
        )
        
        # Train
        print("\nStarting training...")
        trainer.train()
        
        # Save
        print(f"\nSaving model to {self.output_dir}")
        trainer.save_model(self.output_dir)
        self.tokenizer.save_pretrained(self.output_dir)
        
        print("\nTraining complete!")
    
    def _has_flash_attn(self) -> bool:
        """Check if Flash Attention 2 is available."""
        try:
            import flash_attn
            return True
        except ImportError:
            return False


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="DeltaNet LoRA Training")
    parser.add_argument("--model", default="Qwen/Qwen3.5-32B", help="Model name")
    parser.add_argument("--dataset", default="agentic_planning_sft.jsonl", help="Dataset path")
    parser.add_argument("--output-dir", default="./delta_net_lora_output", help="Output directory")
    parser.add_argument("--rank", type=int, default=16, help="LoRA rank")
    parser.add_argument("--alpha", type=int, default=32, help="LoRA alpha")
    parser.add_argument("--epochs", type=float, default=1.0, help="Number of epochs")
    
    args = parser.parse_args()
    
    trainer = DeltaNetTrainer(
        model_name=args.model,
        output_dir=args.output_dir,
        dataset_path=args.dataset,
        r=args.rank,
        lora_alpha=args.alpha,
    )
    
    trainer.train()


if __name__ == "__main__":
    main()
