"""
Phase 3: Mac Optimization & Quantization for MLX

Converts merged model weights to 6-bit MLX format for efficient inference
on Apple Silicon Macs with 64GB RAM.
"""

import os
import subprocess
import sys
from pathlib import Path
from typing import Optional, List


class MLXQuantizer:
    """Handle MLX model conversion and quantization."""
    
    def __init__(self, hf_path: str, mlx_path: str, q_bits: int = 6):
        """
        Initialize quantizer.
        
        Args:
            hf_path: Path to HuggingFace model folder or model id
            mlx_path: Output path for MLX model
            q_bits: Quantization bits (4, 5, 6, or 8)
        """
        self.hf_path = hf_path
        self.mlx_path = mlx_path
        self.q_bits = q_bits
    
    def check_dependencies(self) -> bool:
        """Verify MLX dependencies are installed."""
        print("Checking MLX dependencies...")
        
        try:
            import mlx
            import mlx_lm
            print("  ✓ MLX libraries available")
            return True
        except ImportError as e:
            print(f"  ✗ Missing MLX dependencies: {e}")
            print("  Run: pip install -U mlx-lm mlx")
            return False
    
    def update_mlx(self) -> bool:
        """Update MLX packages to latest version."""
        print("Updating MLX packages...")
        try:
            subprocess.check_call([
                sys.executable, "-m", "pip", "install", "-U",
                "mlx-lm", "mlx"
            ])
            print("  ✓ MLX updated")
            return True
        except subprocess.CalledProcessError as e:
            print(f"  ✗ Update failed: {e}")
            return False
    
    def convert_to_mlx(self) -> bool:
        """Convert model to MLX format with quantization."""
        print(f"\nConverting model to {self.q_bits}-bit MLX format...")
        print(f"  Source: {self.hf_path}")
        print(f"  Target: {self.mlx_path}")
        
        try:
            result = subprocess.run([
                sys.executable, "-m", "mlx_lm.convert",
                "--hf-path", self.hf_path,
                "--q-bits", str(self.q_bits),
                "--mlx-path", self.mlx_path,
            ], check=True)
            
            print(f"\n  ✓ Conversion complete")
            self._print_model_info()
            return True
            
        except subprocess.CalledProcessError as e:
            print(f"\n  ✗ Conversion failed: {e}")
            return False
    
    def _print_model_info(self) -> None:
        """Print information about converted model."""
        mlx_dir = Path(self.mlx_path)
        if mlx_dir.exists():
            total_size = sum(
                f.stat().st_size for f in mlx_dir.rglob("*") 
                if f.is_file() and f.suffix in [".safetensors", ".npz"]
            )
            print(f"\n  Model size: {total_size / (1024**3):.2f} GB")
            print(f"  Estimated VRAM: ~{total_size / (1024**3) * 1.5:.1f} GB")


class MLXInferenceTester:
    """Test MLX model inference."""
    
    def __init__(self, model_path: str):
        self.model_path = model_path
    
    def quick_test(
        self,
        prompt: str,
        max_tokens: int = 512,
        temperature: float = 0.7
    ) -> str:
        """Run a quick inference test."""
        print(f"\nRunning inference test...")
        print(f"  Model: {self.model_path}")
        print(f"  Prompt: {prompt[:100]}...")
        
        try:
            result = subprocess.run([
                sys.executable, "-m", "mlx_lm.generate",
                "--model", self.model_path,
                "--prompt", prompt,
                "--max-tokens", str(max_tokens),
                "--temp", str(temperature),
            ], capture_output=True, text=True, check=True)
            
            output = result.stdout
            print(f"\n  Output preview:")
            print(f"  {'─'*60}")
            print(output[:500] if len(output) > 500 else output)
            if len(output) > 500:
                print(f"  ... ({len(output)} tokens total)")
            print(f"  {'─'*60}")
            
            return output
            
        except subprocess.CalledProcessError as e:
            print(f"\n  ✗ Inference failed: {e}")
            print(f"  stderr: {e.stderr}")
            return ""
    
    def benchmark(
        self,
        prompt: str = "Explain quantum computing in simple terms.",
        num_tokens: int = 256
    ) -> dict:
        """Run a performance benchmark."""
        print(f"\nRunning benchmark...")
        
        try:
            result = subprocess.run([
                sys.executable, "-m", "mlx_lm.generate",
                "--model", self.model_path,
                "--prompt", prompt,
                "--max-tokens", str(num_tokens),
                "--verbose",
            ], capture_output=True, text=True, check=True)
            
            # Parse benchmark output
            output = result.stdout
            metrics = {}
            
            for line in output.split("\n"):
                if "tokens/sec" in line:
                    try:
                        metrics["tokens_per_sec"] = float(line.split()[0])
                    except:
                        pass
            
            print(f"  Benchmark results:")
            for key, value in metrics.items():
                print(f"    {key}: {value}")
            
            return metrics
            
        except subprocess.CalledProcessError as e:
            print(f"\n  ✗ Benchmark failed: {e}")
            return {}


def merge_lora_weights(
    base_model_path: str,
    lora_adapter_path: str,
    output_path: str,
    device: str = "cpu"
) -> bool:
    """Merge LoRA adapters into base model."""
    print(f"\nMerging LoRA weights...")
    print(f"  Base model: {base_model_path}")
    print(f"  LoRA adapter: {lora_adapter_path}")
    print(f"  Output: {output_path}")
    
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel
        import torch
        
        # Load base model
        print("  Loading base model...")
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_path,
            torch_dtype=torch.float16,
            device_map=device,
        )
        tokenizer = AutoTokenizer.from_pretrained(base_model_path)
        
        # Load LoRA adapter
        print("  Loading LoRA adapter...")
        model = PeftModel.from_pretrained(base_model, lora_adapter_path)
        
        # Merge weights
        print("  Merging weights...")
        model = model.merge_and_unload()
        
        # Save merged model
        print("  Saving merged model...")
        model.save_pretrained(output_path)
        tokenizer.save_pretrained(output_path)
        
        print(f"  ✓ Merge complete: {output_path}")
        return True
        
    except Exception as e:
        print(f"  ✗ Merge failed: {e}")
        return False


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="MLX Quantization Pipeline")
    parser.add_argument("--hf-path", required=True, help="HuggingFace model path")
    parser.add_argument("--mlx-path", default="./Qwen3.6-35B-Agentic-6bit-mlx", help="MLX output path")
    parser.add_argument("--q-bits", type=int, default=6, choices=[4, 5, 6, 8], help="Quantization bits")
    parser.add_argument("--update", action="store_true", help="Update MLX packages")
    parser.add_argument("--test", action="store_true", help="Run inference test")
    parser.add_argument("--benchmark", action="store_true", help="Run benchmark")
    parser.add_argument("--merge-lora", type=str, help="Path to LoRA adapter to merge")
    parser.add_argument("--merge-output", default="./merged_qwen36_defensive_bf16", help="Merge output path")
    
    args = parser.parse_args()
    
    # Update if requested
    if args.update:
        quantizer = MLXQuantizer(args.hf_path, args.mlx_path, args.q_bits)
        if not quantizer.update_mlx():
            return 1
    
    # Check dependencies
    quantizer = MLXQuantizer(args.hf_path, args.mlx_path, args.q_bits)
    if not quantizer.check_dependencies():
        print("\nInstalling MLX...")
        if not quantizer.update_mlx():
            return 1
    
    # Merge LoRA if specified
    if args.merge_lora:
        if not merge_lora_weights(args.hf_path, args.merge_lora, args.merge_output):
            return 1
        # Use merged model for conversion
        hf_path = args.merge_output
    else:
        hf_path = args.hf_path
    
    # Convert to MLX
    quantizer.hf_path = hf_path
    if not quantizer.convert_to_mlx():
        return 1
    
    # Test inference if requested
    if args.test:
        tester = MLXInferenceTester(args.mlx_path)
        tester.quick_test(
            "Create a defensive PRD for a Redis-based rate limiter.",
            max_tokens=512
        )
    
    # Benchmark if requested
    if args.benchmark:
        tester = MLXInferenceTester(args.mlx_path)
        tester.benchmark()
    
    print("\n" + "="*60)
    print("MLX quantization pipeline complete!")
    print(f"Model available at: {args.mlx_path}")
    print("="*60)
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
