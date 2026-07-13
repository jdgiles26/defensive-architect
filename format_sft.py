"""
Phase 1: SFT Dataset Preparation and Hybrid Merging

This script formats DIY Gemini data and merges it with external reasoning traces
from Hugging Face datasets for a comprehensive SFT dataset.
"""

import json
import random
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass


@dataclass
class DatasetConfig:
    """Configuration for dataset sources and mixing ratios."""
    # External datasets from Hugging Face
    fable_dataset: str = "DavidrPatton/Fable-5-GLM-5.2-Traces"
    claude_reasoning_dataset: str = "angrygiraffe/claude-opus-4.6-4.7-reasoning-8.7k"
    
    # Mixing ratios (should sum to 1.0)
    diy_ratio: float = 0.3
    fable_ratio: float = 0.5
    claude_ratio: float = 0.2
    
    # Validation settings
    min_length: int = 50
    max_length: int = 32000


class SFTDatasetFormatter:
    """Format and merge datasets for Supervised Fine-Tuning."""
    
    def __init__(self, config: Optional[DatasetConfig] = None):
        self.config = config or DatasetConfig()
        self.stats = {
            "diy_loaded": 0,
            "fable_loaded": 0,
            "claude_loaded": 0,
            "diy_valid": 0,
            "fable_valid": 0,
            "claude_valid": 0,
            "merged_total": 0
        }
    
    def format_item(self, prompt: str, completion: str) -> Dict[str, Any]:
        """Format a single prompt-completion pair into SFT messages format."""
        return {
            "messages": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": completion}
            ]
        }
    
    def format_conversation(self, messages: List[Dict[str, str]]) -> Dict[str, Any]:
        """Format a conversation into SFT format."""
        return {
            "messages": messages
        }
    
    def validate_item(self, item: Dict[str, Any]) -> bool:
        """Validate an SFT item meets quality criteria."""
        if "messages" not in item:
            return False
        
        messages = item["messages"]
        if not isinstance(messages, list) or len(messages) < 2:
            return False
        
        # Check message roles
        roles = [msg.get("role") for msg in messages]
        if "user" not in roles or "assistant" not in roles:
            return False
        
        # Check content length
        total_length = sum(len(msg.get("content", "")) for msg in messages)
        if total_length < self.config.min_length or total_length > self.config.max_length:
            return False
        
        return True
    
    def load_diy_data(self, input_file: str) -> List[Dict[str, Any]]:
        """Load and format DIY Gemini data."""
        print(f"Loading DIY data from: {input_file}")
        formatted_items = []
        
        with open(input_file, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                    
                try:
                    data = json.loads(line)
                    prompt = data.get("prompt", "")
                    completion = data.get("completion", "")
                    
                    if prompt and completion:
                        formatted = self.format_item(prompt, completion)
                        if self.validate_item(formatted):
                            formatted["source"] = "diy"
                            formatted["topic"] = data.get("topic", "unknown")
                            formatted_items.append(formatted)
                            self.stats["diy_valid"] += 1
                        else:
                            print(f"  Warning: Invalid DIY item skipped")
                    else:
                        print(f"  Warning: Missing prompt or completion")
                    
                    self.stats["diy_loaded"] += 1
                    
                except json.JSONDecodeError as e:
                    print(f"  Warning: JSON parse error: {e}")
        
        print(f"  DIY: {self.stats['diy_valid']}/{self.stats['diy_loaded']} valid items")
        return formatted_items
    
    def load_huggingface_dataset(self, dataset_name: str, max_samples: int = None) -> List[Dict[str, Any]]:
        """Load dataset from Hugging Face."""
        try:
            from datasets import load_dataset
            
            print(f"Loading HuggingFace dataset: {dataset_name}")
            dataset = load_dataset(dataset_name, split="train", trust_remote_code=True)
            
            if max_samples:
                dataset = dataset.select(range(min(max_samples, len(dataset))))
            
            formatted_items = []
            valid_count = 0
            
            for item in dataset:
                try:
                    # Handle different dataset formats
                    if "conversations" in item:
                        messages = item["conversations"]
                        if isinstance(messages, str):
                            messages = json.loads(messages)
                        formatted = self.format_conversation(messages)
                    elif "input" in item and "target" in item:
                        formatted = self.format_item(item["input"], item["target"])
                    elif "question" in item and "answer" in item:
                        formatted = self.format_item(item["question"], item["answer"])
                    else:
                        continue
                    
                    if self.validate_item(formatted):
                        formatted["source"] = dataset_name.split("/")[-1]
                        formatted_items.append(formatted)
                        valid_count += 1
                        
                except Exception as e:
                    continue
            
            print(f"  {dataset_name}: {valid_count} valid items")
            return formatted_items
            
        except ImportError:
            print(f"  Warning: datasets library not installed. Skip{dataset_name}")
            print(f"  Install with: pip install datasets")
            return []
        except Exception as e:
            print(f"  Error loading {dataset_name}: {e}")
            return []
    
    def hybrid_merge(
        self,
        diy_items: List[Dict],
        fable_items: List[Dict],
        claude_items: List[Dict]
    ) -> List[Dict]:
        """Merge datasets according to configured ratios."""
        print("\nPerforming hybrid merge...")
        print(f"  DIY: {len(diy_items)} items")
        print(f"  Fable: {len(fable_items)} items")
        print(f"  Claude: {len(claude_items)} items")
        
        total_target = (
            len(diy_items) * self.config.diy_ratio +
            len(fable_items) * self.config.fable_ratio +
            len(claude_items) * self.config.claude_ratio
        )
        
        # Calculate samples from each source
        diy_samples = int(total_target * self.config.diy_ratio)
        fable_samples = int(total_target * self.config.fable_ratio)
        claude_samples = int(total_target * self.config.claude_ratio)
        
        # Sample from each dataset
        merged = []
        
        if diy_items:
            merged.extend(random.sample(diy_items, min(diy_samples, len(diy_items))))
        if fable_items:
            merged.extend(random.sample(fable_items, min(fable_samples, len(fable_items))))
        if claude_items:
            merged.extend(random.sample(claude_items, min(claude_samples, len(claude_items))))
        
        # Shuffle merged dataset
        random.shuffle(merged)
        
        self.stats["merged_total"] = len(merged)
        
        print(f"\n  Merge complete: {len(merged)} total items")
        print(f"  DIY: {sum(1 for i in merged if i.get('source') == 'diy')}")
        print(f"  Fable: {sum(1 for i in merged if i.get('source') == 'Fable-5-GLM-5.2-Traces')}")
        print(f"  Claude: {sum(1 for i in merged if i.get('source') == 'claude-opus-4.6-4.7-reasoning-8.7k')}")
        
        return merged
    
    def save_dataset(
        self,
        items: List[Dict],
        output_file: str,
        format_type: str = "jsonl"
    ) -> None:
        """Save dataset to file."""
        print(f"\nSaving {len(items)} items to: {output_file}")
        
        if format_type == "jsonl":
            with open(output_file, "w") as f:
                for item in items:
                    f.write(json.dumps(item) + "\n")
        elif format_type == "json":
            with open(output_file, "w") as f:
                json.dump(items, f, indent=2)
        else:
            raise ValueError(f"Unknown format: {format_type}")
        
        print(f"  Saved successfully")
    
    def create_train_test_split(
        self,
        items: List[Dict],
        test_ratio: float = 0.1,
        seed: int = 42
    ) -> tuple:
        """Split dataset into training and test sets."""
        random.seed(seed)
        shuffled = items.copy()
        random.shuffle(shuffled)
        
        split_idx = int(len(shuffled) * (1 - test_ratio))
        train_set = shuffled[:split_idx]
        test_set = shuffled[split_idx:]
        
        print(f"Train/Test split: {len(train_set)}/{len(test_set)}")
        return train_set, test_set


def main():
    """Main function to format and merge SFT datasets."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Format and Merge SFT Datasets")
    parser.add_argument("--diy-input", default="raw_gemini_outputs.jsonl", help="DIY Gemini data input")
    parser.add_argument("--output", default="agentic_planning_sft.jsonl", help="Output file")
    parser.add_argument("--output-format", choices=["jsonl", "json"], default="jsonl", help="Output format")
    parser.add_argument("--test-ratio", type=float, default=0.1, help="Test set ratio")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    
    # Dataset loading options
    parser.add_argument("--load-fable", action="store_true", help="Load Fable dataset")
    parser.add_argument("--load-claude", action="store_true", help="Load Claude reasoning dataset")
    parser.add_argument("--fable-max", type=int, default=5000, help="Max Fable samples")
    parser.add_argument("--claude-max", type=int, default=2000, help="Max Claude samples")
    
    # Ratio configuration
    parser.add_argument("--diy-ratio", type=float, default=0.3, help="DIY data ratio")
    parser.add_argument("--fable-ratio", type=float, default=0.5, help="Fable data ratio")
    parser.add_argument("--claude-ratio", type=float, default=0.2, help="Claude data ratio")
    
    args = parser.parse_args()
    
    # Create config
    config = DatasetConfig(
        diy_ratio=args.diy_ratio,
        fable_ratio=args.fable_ratio,
        claude_ratio=args.claude_ratio
    )
    
    formatter = SFTDatasetFormatter(config)
    
    # Load DIY data
    diy_items = formatter.load_diy_data(args.diy_input)
    
    # Load external datasets if requested
    fable_items = []
    claude_items = []
    
    if args.load_fable:
        fable_items = formatter.load_huggingface_dataset(
            config.fable_dataset, args.fable_max
        )
    
    if args.load_claude:
        claude_items = formatter.load_huggingface_dataset(
            config.claude_reasoning_dataset, args.claude_max
        )
    
    # Merge datasets
    if fable_items or claude_items:
        merged = formatter.hybrid_merge(diy_items, fable_items, claude_items)
    else:
        print("\nNo external datasets loaded. Using DIY data only.")
        merged = diy_items
    
    # Create train/test split
    train_set, test_set = formatter.create_train_test_split(
        merged, args.test_ratio, args.seed
    )
    
    # Save datasets
    formatter.save_dataset(train_set, args.output, args.output_format)
    formatter.save_dataset(test_set, args.output.replace(".jsonl", "_test.jsonl"), args.output_format)
    
    print(f"\n{'='*60}")
    print("Dataset preparation complete!")
    print(f"Training set: {args.output}")
    print(f"Test set: {args.output.replace('.jsonl', '_test.jsonl')}")


if __name__ == "__main__":
    main()
