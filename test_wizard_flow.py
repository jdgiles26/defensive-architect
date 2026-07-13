import subprocess
import time
import urllib.request
import json
import sys
import os
from pathlib import Path

PORT = 7862
URL = f"http://127.0.0.1:{PORT}"

def post(endpoint, data=None):
    req = urllib.request.Request(
        f"{URL}{endpoint}",
        data=json.dumps(data).encode("utf-8") if data is not None else None,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST"
    )
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read().decode("utf-8"))

def get(endpoint):
    with urllib.request.urlopen(f"{URL}{endpoint}") as resp:
        return json.loads(resp.read().decode("utf-8"))

def run():
    # 1. Start wizard server in background
    print("Starting wizard server...")
    log_file = open("wizard_server_test.log", "w", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, "wizard.py", "--port", str(PORT)],
        stdout=log_file,
        stderr=log_file,
        text=True
    )
    
    # Wait for server to start
    started = False
    for _ in range(30):
        try:
            get("/api/state")
            started = True
            break
        except Exception:
            time.sleep(1)
            
    if not started:
        print("Error: Server failed to start")
        proc.kill()
        log_file.close()
        with open("wizard_server_test.log", "r") as f:
            print("SERVER LOGS:", f.read())
        sys.exit(1)
        
    print("Server started successfully.")
    
    try:
        # 2. Reset state
        print("Resetting state...")
        post("/api/state/reset")
        
        # 3. Setup training model and generation model
        print("Configuring setup...")
        setup_payload = {
            "training_model_path": "/Users/joshua.giles/.cache/huggingface/hub/models--mlx-community--Qwen2.5-7B-Instruct-4bit/snapshots/c26a38f6a37d0a51b4e9a1eb3026530fa35d9fed",
            "training_model_label": "Qwen2.5-7B-Instruct-4bit",
            "training_model_class": "7b",
            "gen_backend": "ollama",
            "gen_model": "llama3.2:3b"
        }
        state = post("/api/setup", setup_payload)
        print("Setup confirmed. Training model:", state["training_model_path"])
        
        # 4. Describe Goal & Parse
        print("Parsing goal...")
        goal_payload = {
            "goal_text": "A model that writes defensive Python code with type hints."
        }
        post("/api/goal/parse", goal_payload)
        
        # Poll for goal parsed
        for _ in range(120):
            state = get("/api/state")
            if state["completed"].get("goal"):
                print("Goal parsed successfully!")
                break
            time.sleep(2)
        else:
            raise RuntimeError("Goal parsing timed out")
            
        # 5. Generate Dataset
        print("Generating dataset...")
        gen_payload = {
            "n_samples": 10
        }
        post("/api/generate", gen_payload)
        
        # Poll for generation
        for _ in range(300):
            state = get("/api/state")
            if state["completed"].get("generate"):
                print("Dataset generation completed!")
                break
            time.sleep(2)
        else:
            raise RuntimeError("Dataset generation timed out")
            
        # 6. Review & Approve
        print("Approving dataset...")
        review_payload = {
            "rows": [],
            "action": "approve",
            "system_prompt": "You are a defensive Python coder. Write code with strict type hints."
        }
        post("/api/dataset/review", review_payload)
        
        # Poll for review done
        for _ in range(30):
            state = get("/api/state")
            if state["completed"].get("review"):
                print("Dataset approved!")
                break
            time.sleep(1)
        else:
            raise RuntimeError("Dataset approval timed out")
            
        # 7. Configure Training
        print("Configuring training...")
        train_cfg = {
            "iters": 5,
            "batch_size": 1,
            "rank": 8,
            "num_layers": 2,
            "learning_rate": 1e-5
        }
        post("/api/train/configure", train_cfg)
        
        # Poll for configuration
        for _ in range(30):
            state = get("/api/state")
            if state["completed"].get("configure"):
                print("Training configured!")
                break
            time.sleep(1)
        else:
            raise RuntimeError("Training configuration timed out")
            
        # 8. Run Training
        print("Running training...")
        post("/api/train/run", {})
        
        # Poll for training done
        for _ in range(300):
            state = get("/api/state")
            if state["completed"].get("train"):
                print("LoRA Training finished successfully!")
                break
            time.sleep(2)
        else:
            raise RuntimeError("Training timed out or failed")
            
        # 9. Export
        print("Exporting model (Fusing LoRA adapters)...")
        export_payload = {
            "quantize": True,
            "qtype": "Q4_K_M"
        }
        post("/api/export", export_payload)
        
        # Poll for export completion
        for _ in range(600):
            state = get("/api/state")
            if state["completed"].get("export"):
                print("Model fusion and GGUF export completed successfully!")
                break
            time.sleep(5)
        else:
            raise RuntimeError("Export timed out or failed")
            
        # 10. Verification of output files
        state = get("/api/state")
        mlx_path = state["final_mlx_path"]
        gguf_path = state["final_gguf_path"]
        modelfile_path = state["modelfile_path"]
        
        print("Verifying outputs:")
        print("MLX path:", mlx_path)
        print("GGUF path:", gguf_path)
        print("Modelfile path:", modelfile_path)
        
        if not mlx_path or not Path(mlx_path).is_dir():
            raise RuntimeError(f"MLX fused model directory does not exist: {mlx_path}")
        if not gguf_path or not Path(gguf_path).is_file():
            raise RuntimeError(f"GGUF file does not exist: {gguf_path}")
        if not modelfile_path or not Path(modelfile_path).is_file():
            raise RuntimeError(f"Modelfile does not exist: {modelfile_path}")
            
        print("\n🎉 SMOKE TEST COMPLETED SUCCESSFULLY!")
        
    except Exception as e:
        print(f"\n❌ Error occurred during smoke test: {e}")
        sys.exit(1)
    finally:
        print("Stopping server...")
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        try:
            log_file.close()
        except Exception:
            pass
            
if __name__ == "__main__":
    run()
