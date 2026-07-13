"""
Phase 2: DeltaNet-Aware LoRA Configuration and Training

This module provides DeltaNet-specific LoRA configurations for Qwen 3.6-35B-A3B
and other models with Gated DeltaNet architecture.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from enum import Enum


class ModelArchitecture(Enum):
    """Supported model architectures."""
    QWEN_3_6_DELTA_NET = "qwen-3.6-delta-net"
    QWEN_STANDARD = "qwen-standard"
    LLAMA = "llama"
    MISTRAL = "mistral"


@dataclass
class LoRAConfig:
    """LoRA configuration with DeltaNet-aware targets."""
    
    # Rank and alpha
    r: int = 16
    lora_alpha: int = 32
    
    # Target modules - DeltaNet specific
    target_modules: List[str] = field(default_factory=lambda: [
        # DeltaNet linear attention layers (essential)
        "linear_attn.in_proj_qkv",
        "linear_attn.in_proj_z",
        "linear_attn.out_proj",
        
        # MoE routing gates
        "wg",
        
        # Standard attention projections
        "q_proj", "k_proj", "v_proj", "o_proj",
    ])
    
    # Training parameters
    lora_dropout: float = 0.05
    bias: str = "none"
    task_type: str = "CAUSAL_LM"
    
    # Advanced settings
    modules_to_save: Optional[List[str]] = None
    init_lora_weights: bool = True
    
    # QLoRA specific
    use_rslora: bool = False
    rank_pattern: Optional[Dict] = None
    alpha_pattern: Optional[Dict] = None


class DeltaNetLoRAConfigurator:
    """Generate LoRA configurations for DeltaNet models."""
    
    # Architecture-specific target modules
    ARCHITECTURE_TARGETS: Dict[ModelArchitecture, List[str]] = {
        ModelArchitecture.QWEN_3_6_DELTA_NET: [
            # DeltaNet linear attention - CRITICAL for Gated DeltaNet
            "linear_attn.in_proj_qkv",  # Combined QKV projection
            "linear_attn.in_proj_z",     # Gating projection
            "linear_attn.out_proj",      # Output projection
            
            # MoE components
            "wg",                        # Routing gate
            "gate_proj", "up_proj", "down_proj",  # MLP layers
            
            # Standard attention (fallback)
            "q_proj", "k_proj", "v_proj", "o_proj",
        ],
        ModelArchitecture.QWEN_STANDARD: [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        ModelArchitecture.LLAMA: [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        ModelArchitecture.MISTRAL: [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    }
    
    def __init__(self, architecture: ModelArchitecture = ModelArchitecture.QWEN_3_6_DELTA_NET):
        self.architecture = architecture
    
    def get_target_modules(self) -> List[str]:
        """Get target modules for the configured architecture."""
        return self.ARCHITECTURE_TARGETS[self.architecture].copy()
    
    def create_peft_config(self) -> Dict[str, Any]:
        """Create PEFT LoRA configuration dictionary."""
        from peft import LoraConfig, TaskType
        
        config = LoraConfig(
            r=self.default_config.r,
            lora_alpha=self.default_config.lora_alpha,
            target_modules=self.get_target_modules(),
            lora_dropout=self.default_config.lora_dropout,
            bias=self.default_config.bias,
            task_type=TaskType.CAUSAL_LM,
            modules_to_save=self.default_config.modules_to_save,
            init_lora_weights=self.default_config.init_lora_weights,
            use_rslora=self.default_config.use_rslora,
        )
        
        return config
    
    @property
    def default_config(self) -> LoRAConfig:
        """Get default LoRA config for current architecture."""
        if self.architecture == ModelArchitecture.QWEN_3_6_DELTA_NET:
            return LoRAConfig(
                r=16,
                lora_alpha=32,
                target_modules=self.get_target_modules(),
                lora_dropout=0.05,
            )
        else:
            return LoRAConfig()
    
    def create_training_args(self) -> Dict[str, Any]:
        """Create training arguments optimized for DeltaNet models."""
        return {
            # Per-device batch sizes
            "per_device_train_batch_size": 1,
            "per_device_eval_batch_size": 1,
            
            # Gradient accumulation for effective larger batch
            "gradient_accumulation_steps": 16,
            
            # Learning rate - conservative for stability
            "learning_rate": 2e-4,
            "warmup_ratio": 0.1,
            
            # Optimization
            "lr_scheduler_type": "cosine",
            "weight_decay": 0.01,
            
            # Precision - bf16 recommended for DeltaNet
            "fp16": False,
            "bf16": True,
            "tf32": True,
            
            # Logging and checkpointing
            "logging_steps": 10,
            "save_steps": 100,
            "eval_steps": 100,
            
            # Other settings
            "max_grad_norm": 1.0,
            "gradient_checkpointing": True,
            "report_to": "wandb",
        }


def create_delta_net_lora_config(
    model_name: str = "Qwen/Qwen3.5-32B",
    output_dir: str = "./delta_net_lora_output",
    dataset_path: str = "./agentic_planning_sft.jsonl",
    r: int = 16,
    lora_alpha: int = 32,
) -> Dict[str, Any]:
    """Create complete training configuration for DeltaNet LoRA fine-tuning."""
    
    configurator = DeltaNetLoRAConfigurator(ModelArchitecture.QWEN_3_6_DELTA_NET)
    
    # Override with custom values
    configurator.default_config.r = r
    configurator.default_config.lora_alpha = lora_alpha
    
    return {
        "model_name_or_path": model_name,
        "output_dir": output_dir,
        "dataset_path": dataset_path,
        "lora_config": configurator.create_peft_config(),
        "training_args": configurator.create_training_args(),
        "target_modules": configurator.get_target_modules(),
    }


def export_config_to_yaml(config: Dict[str, Any], output_path: str = "lora_config.yaml"):
    """Export configuration to YAML file."""
    import yaml
    
    # Convert non-serializable objects
    exportable_config = config.copy()
    if "lora_config" in exportable_config:
        lora = exportable_config["lora_config"]
        exportable_config["lora_config"] = {
            "r": lora.r,
            "lora_alpha": lora.lora_alpha,
            "target_modules": lora.target_modules,
            "lora_dropout": lora.lora_dropout,
            "task_type": str(lora.task_type),
        }
    
    with open(output_path, "w") as f:
        yaml.dump(exportable_config, f, default_flow_style=False)
    
    print(f"Configuration exported to: {output_path}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="DeltaNet LoRA Configuration")
    parser.add_argument("--model", default="Qwen/Qwen3.5-32B", help="Model name")
    parser.add_argument("--output-dir", default="./delta_net_lora_output", help="Output directory")
    parser.add_argument("--dataset", default="./agentic_planning_sft.jsonl", help="Dataset path")
    parser.add_argument("--rank", type=int, default=16, help="LoRA rank")
    parser.add_argument("--alpha", type=int, default=32, help="LoRA alpha")
    parser.add_argument("--export-yaml", action="store_true", help="Export to YAML")
    
    args = parser.parse_args()
    
    config = create_delta_net_lora_config(
        model_name=args.model,
        output_dir=args.output_dir,
        dataset_path=args.dataset,
        r=args.rank,
        lora_alpha=args.alpha,
    )
    
    print("DeltaNet LoRA Configuration:")
    print(f"  Model: {config['model_name_or_path']}")
    print(f"  Rank: {args.rank}")
    print(f"  Alpha: {args.alpha}")
    print(f"  Target modules: {len(config['target_modules'])}")
    for module in config['target_modules']:
        print(f"    - {module}")
    
    if args.export_yaml:
        export_config_to_yaml(config)
