#!/bin/bash

# Training Monitor for AMD Instinct MI50
# Monitors GPU usage, temperature, and training progress

OUTPUT_DIR="./gemma3-cuad-finetuned"

echo "╔═══════════════════════════════════════════════════════════════╗"
echo "║   AMD MI50 Training Monitor                                   ║"
echo "╚═══════════════════════════════════════════════════════════════╝"
echo ""

show_gpu_stats() {
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "🖥️  GPU STATUS"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    
    rocm-smi --showproductname --showmeminfo vram --showtemp --showuse
    
    echo ""
}

show_training_progress() {
    if [ ! -d "$OUTPUT_DIR" ]; then
        echo "⚠️  Training directory not found: $OUTPUT_DIR"
        echo "   Training hasn't started yet."
        return
    fi
    
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "📊 TRAINING PROGRESS"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    
    if [ -f "$OUTPUT_DIR/trainer_state.json" ]; then
        python3 << 'PYTHON'
import json
import sys
from pathlib import Path

try:
    with open("./gemma3-cuad-finetuned/trainer_state.json") as f:
        state = json.load(f)
    
    current_step = state.get("global_step", 0)
    max_steps = state.get("max_steps", 0)
    epoch = state.get("epoch", 0)
    
    print(f"Current Step: {current_step}/{max_steps}")
    print(f"Current Epoch: {epoch:.2f}")
    if max_steps > 0:
        progress = (current_step / max_steps) * 100
        print(f"Progress: {progress:.1f}%")
        print(f"Progress bar: [{'=' * int(progress/2)}{' ' * (50-int(progress/2))}]")
    
    log_history = state.get("log_history", [])
    if log_history:
        latest = log_history[-1]
        if "loss" in latest:
            print(f"\nLatest Loss: {latest['loss']:.4f}")
        if "learning_rate" in latest:
            print(f"Learning Rate: {latest['learning_rate']:.2e}")
        
        # Show recent history
        if len(log_history) > 5:
            print("\nRecent Loss History:")
            for entry in log_history[-5:]:
                if "loss" in entry:
                    step = entry.get("step", "?")
                    loss = entry["loss"]
                    print(f"  Step {step:>6}: {loss:.4f}")

except FileNotFoundError:
    print("Training state file not found yet.")
except Exception as e:
    print(f"Error reading training state: {e}")
PYTHON
    else
        echo "Training state file not found yet."
        echo "Training might be in initialization phase."
    fi
    
    echo ""
}

show_checkpoints() {
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "💾 CHECKPOINTS"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    
    if [ -d "$OUTPUT_DIR" ]; then
        if ls "$OUTPUT_DIR"/checkpoint-* 1> /dev/null 2>&1; then
            for checkpoint in "$OUTPUT_DIR"/checkpoint-*; do
                if [ -d "$checkpoint" ]; then
                    size=$(du -sh "$checkpoint" | cut -f1)
                    modified=$(stat -c %y "$checkpoint" 2>/dev/null | cut -d' ' -f1-2)
                    echo "  $(basename $checkpoint) - ${size} - ${modified}"
                fi
            done
        else
            echo "  No checkpoints saved yet."
        fi
    else
        echo "  Training directory not found."
    fi
    
    echo ""
}

show_tensorboard_info() {
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "📈 TENSORBOARD"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    
    if [ -d "$OUTPUT_DIR/logs" ]; then
        echo "  Logs directory: $OUTPUT_DIR/logs"
        echo "  To view TensorBoard:"
        echo "    tensorboard --logdir=$OUTPUT_DIR/logs"
    else
        echo "  No TensorBoard logs yet."
    fi
    
    echo ""
}

# Main execution
if [ "$1" == "--watch" ]; then
    # Continuous monitoring
    echo "Starting continuous monitoring (Ctrl+C to exit)..."
    echo "Updating every 10 seconds..."
    echo ""
    
    while true; do
        clear
        echo "╔═══════════════════════════════════════════════════════════════╗"
        echo "║   AMD MI50 Training Monitor - $(date '+%Y-%m-%d %H:%M:%S')    ║"
        echo "╚═══════════════════════════════════════════════════════════════╝"
        echo ""
        
        show_gpu_stats
        show_training_progress
        show_checkpoints
        
        echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
        echo "Press Ctrl+C to exit"
        
        sleep 10
    done
else
    # Single snapshot
    show_gpu_stats
    show_training_progress
    show_checkpoints
    show_tensorboard_info
    
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo ""
    echo "💡 Tip: Run './amd_monitor.sh --watch' for continuous monitoring"
    echo ""
fi
