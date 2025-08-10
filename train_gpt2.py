#!/usr/bin/env python3
"""
Enhanced GPT-2 Training Script for EthicalGPT
Features:
- Advanced memory optimization and GPU utilization
- Robust checkpointing and recovery
- Real-time monitoring and metrics
- Adaptive learning rate scheduling
- Comprehensive error handling
- Performance profiling
- Multi-GPU support
- Advanced data preprocessing
"""

import argparse
import os
import signal
import sys
import json
import shutil
import logging
import gc
try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False
    # We'll log this warning after logger is configured
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, Dict, Any, List
from contextlib import contextmanager

# Third-party imports
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from datasets import load_dataset, Dataset, DatasetDict, IterableDataset, IterableDatasetDict
from transformers import (
    GPT2TokenizerFast, 
    GPT2LMHeadModel, 
    GPT2Config,
    DataCollatorForLanguageModeling,
    Trainer, 
    TrainingArguments,
    TrainerCallback,
    EarlyStoppingCallback,
    get_linear_schedule_with_warmup,
    get_cosine_schedule_with_warmup
)
from transformers.trainer_utils import set_seed, get_last_checkpoint
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    # We'll log this warning after logger is configured
from tqdm.auto import tqdm
import matplotlib.pyplot as plt
try:
    import seaborn as sns
    SEABORN_AVAILABLE = True
except ImportError:
    SEABORN_AVAILABLE = False
    # We'll log this warning after logger is configured
import itertools
import inspect

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('training.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# Log import warnings after logger is configured
if not PSUTIL_AVAILABLE:
    logger.warning("psutil not available. System monitoring will be limited.")
if not WANDB_AVAILABLE:
    logger.warning("Weights & Biases not available. Set --use_wandb=False to disable.")
if not SEABORN_AVAILABLE:
    logger.warning("Seaborn not available. Some visualizations may be limited.")

# Test GPU utilization monitoring availability
PYNVM_AVAILABLE = True
if torch.cuda.is_available():
    try:
        # Test if pynvml is available by trying to get GPU utilization
        torch.cuda.utilization(0)
    except (ModuleNotFoundError, ImportError):
        PYNVM_AVAILABLE = False
        logger.warning("pynvml not available. GPU utilization monitoring will be disabled.")

class SystemMonitor:
    """Monitor system resources during training"""
    
    def __init__(self):
        self.start_time = time.time()
        self.memory_usage = []
        self.gpu_usage = []
        self.timestamps = []
        
    def log_metrics(self):
        """Log current system metrics"""
        metrics = {'timestamp': time.time() - self.start_time}
        
        if PSUTIL_AVAILABLE:
            # CPU and memory
            cpu_percent = psutil.cpu_percent(interval=1)
            memory = psutil.virtual_memory()
            
            current_time = time.time() - self.start_time
            self.timestamps.append(current_time)
            self.memory_usage.append(memory.percent)
            
            metrics.update({
                'cpu_percent': cpu_percent,
                'memory_percent': memory.percent,
                'memory_available_gb': memory.available / 1024**3,
            })
        else:
            # Fallback metrics
            metrics.update({
                'cpu_percent': 0.0,
                'memory_percent': 0.0,
                'memory_available_gb': 0.0,
            })
        
        # GPU metrics (always available if CUDA is available)
        gpu_metrics = {}
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                gpu_metrics[f'gpu_{i}_memory_used'] = torch.cuda.memory_allocated(i) / 1024**3
                gpu_metrics[f'gpu_{i}_memory_cached'] = torch.cuda.memory_reserved(i) / 1024**3
                # GPU utilization requires pynvml - make it optional
                if PYNVM_AVAILABLE:
                    gpu_metrics[f'gpu_{i}_utilization'] = torch.cuda.utilization(i)
                else:
                    gpu_metrics[f'gpu_{i}_utilization'] = 0
        
        metrics.update(gpu_metrics)
        return metrics

class AdvancedProgressCallback(TrainerCallback):
    """Enhanced progress tracking with detailed metrics"""
    
    def __init__(self, auto_trainer, backup_interval: int = 5000, 
                 progress_save_interval: int = 100, 
                 system_monitor: Optional[SystemMonitor] = None):
        self.auto_trainer = auto_trainer
        self.backup_interval = backup_interval
        self.progress_save_interval = progress_save_interval
        self.system_monitor = system_monitor
        self.last_backup_step = 0
        self.last_progress_save = 0
        self.last_metrics_log = 0
        self.training_start_time = time.time()
        self.step_times = []
        
    def on_step_begin(self, args, state, control, **kwargs):
        """Log step start time"""
        self.step_start_time = time.time()
        
    def on_step_end(self, args, state, control, **kwargs):
        """Enhanced step end processing"""
        # Calculate step duration
        step_duration = time.time() - self.step_start_time
        self.step_times.append(step_duration)
        
        # Keep only last 1000 step times for memory efficiency
        if len(self.step_times) > 1000:
            self.step_times = self.step_times[-1000:]
        
        # Pause functionality - only check every 100 steps to avoid excessive checking
        if state.global_step % 100 == 0:
            output_dir = self.auto_trainer.args.output_dir
            pause_flag = os.path.join(output_dir, "pause.flag")
            if os.path.exists(pause_flag):
                logger.info("Pause requested. Saving checkpoint and waiting...")
                self.auto_trainer.trainer.save_model(output_dir)
                while os.path.exists(pause_flag):
                    time.sleep(5)
                logger.info("Pause flag removed. Resuming training...")
        
        # Progress saving
        if state.global_step - self.last_progress_save >= self.progress_save_interval:
            self.auto_trainer.save_progress(state.global_step, state.epoch)
            self.last_progress_save = state.global_step
        
        # Backup creation
        if state.global_step - self.last_backup_step >= self.backup_interval:
            self.auto_trainer.create_backup()
            self.last_backup_step = state.global_step
        
        # System metrics logging
        if state.global_step - self.last_metrics_log >= 50:  # Log every 50 steps
            if self.system_monitor:
                metrics = self.system_monitor.log_metrics()
                avg_step_time = np.mean(self.step_times[-100:]) if self.step_times else 0
                metrics.update({
                    'step': state.global_step,
                    'avg_step_time': avg_step_time,
                    'learning_rate': state.learning_rate if hasattr(state, 'learning_rate') else 0
                })
                
                # Log to wandb if available
                if WANDB_AVAILABLE and wandb.run is not None:
                    wandb.log(metrics)
                
                self.last_metrics_log = state.global_step
        
        return control
    
    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        """Enhanced evaluation logging"""
        if metrics:
            eval_metrics = {
                'eval_loss': metrics.get('eval_loss', 0),
                'eval_perplexity': np.exp(metrics.get('eval_loss', 0)),
                'step': state.global_step,
                'epoch': state.epoch
            }
            
            if WANDB_AVAILABLE and wandb.run is not None:
                wandb.log(eval_metrics)
            
            logger.info(f"Evaluation - Step {state.global_step}: Loss={eval_metrics['eval_loss']:.4f}, "
                       f"Perplexity={eval_metrics['eval_perplexity']:.4f}")

class AdvancedAutoSaveTrainer:
    """Enhanced autosave trainer with advanced features"""
    
    def __init__(self, args):
        self.args = args
        self.trainer: Optional[Trainer] = None
        self.start_time = time.time()
        self.system_monitor = SystemMonitor()
        
        # Enhanced directory structure
        self.output_dir = Path(args.output_dir)
        self.checkpoint_dir = self.output_dir / 'checkpoints'
        self.backup_dir = self.output_dir / 'backups'
        self.logs_dir = self.output_dir / 'logs'
        self.metrics_dir = self.output_dir / 'metrics'
        self.progress_file = self.output_dir / 'training_progress.json'
        self.config_file = self.output_dir / 'training_config.json'
        
        self.setup_directories()
        self.setup_signal_handlers()
        self.save_config()
        
    def setup_directories(self):
        """Create enhanced directory structure"""
        for directory in [self.output_dir, self.checkpoint_dir, self.backup_dir, 
                         self.logs_dir, self.metrics_dir]:
            directory.mkdir(parents=True, exist_ok=True)
        
        # Remove any existing pause flags to prevent accidental pausing
        pause_flag = self.output_dir / "pause.flag"
        if pause_flag.exists():
            pause_flag.unlink()
            logger.info("Removed existing pause flag to prevent accidental pausing")
    
    def setup_signal_handlers(self):
        """Enhanced signal handling"""
        def signal_handler(signum, frame):
            logger.info(f"Received signal {signum}. Graceful shutdown initiated...")
            self.emergency_save()
            sys.exit(0)
        
        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)
    
    def save_config(self):
        """Save training configuration"""
        config = {
            'args': vars(self.args),
            'timestamp': datetime.now().isoformat(),
            'system_info': {
                'python_version': sys.version,
                'torch_version': torch.__version__,
                'cuda_available': torch.cuda.is_available(),
                'gpu_count': torch.cuda.device_count() if torch.cuda.is_available() else 0,
                'cpu_count': psutil.cpu_count() if PSUTIL_AVAILABLE else 'Unknown',
                'memory_gb': psutil.virtual_memory().total / 1024**3 if PSUTIL_AVAILABLE else 'Unknown'
            }
        }
        
        with open(self.config_file, 'w') as f:
            json.dump(config, f, indent=2)
    
    def save_progress(self, step: int, epoch: float, loss: Optional[float] = None, 
                     additional_metrics: Optional[Dict[str, Any]] = None):
        """Enhanced progress saving with additional metrics"""
        if step % self.args.progress_save_interval != 0:
            return
        
        progress = {
            'step': step,
            'epoch': epoch,
            'loss': loss,
            'timestamp': datetime.now().isoformat(),
            'training_time': time.time() - self.start_time,
            'args': vars(self.args),
            'system_metrics': self.system_monitor.log_metrics() if self.system_monitor else {},
            'additional_metrics': additional_metrics or {}
        }
        
        # Atomic save operation
        temp_file = self.progress_file.with_suffix('.tmp')
        with open(temp_file, 'w') as f:
            json.dump(progress, f, indent=2)
        
        if self.progress_file.exists():
            backup_file = self.progress_file.with_suffix('.backup')
            shutil.move(str(self.progress_file), str(backup_file))
        
        shutil.move(str(temp_file), str(self.progress_file))
    
    def load_progress(self) -> Optional[Dict[str, Any]]:
        """Load training progress with error handling"""
        if self.progress_file.exists():
            try:
                with open(self.progress_file, 'r') as f:
                    return json.load(f)
            except (json.JSONDecodeError, FileNotFoundError) as e:
                logger.warning(f"Failed to load progress file: {e}")
                # Try backup file
                backup_file = self.progress_file.with_suffix('.backup')
                if backup_file.exists():
                    try:
                        with open(backup_file, 'r') as f:
                            return json.load(f)
                    except:
                        pass
        return None
    
    def emergency_save(self):
        """Enhanced emergency save with comprehensive state preservation"""
        if not self.trainer:
            return
        
        try:
            timestamp = int(time.time())
            emergency_dir = self.backup_dir / f'emergency_{timestamp}'
            emergency_dir.mkdir(exist_ok=True)
            
            logger.info(f"Emergency saving to {emergency_dir}...")
            
            # Save model
            self.trainer.save_model(str(emergency_dir))
            
            # Save training state
            if hasattr(self.trainer, 'state'):
                state_file = emergency_dir / 'training_state.json'
                with open(state_file, 'w') as f:
                    json.dump({
                        'global_step': self.trainer.state.global_step,
                        'epoch': self.trainer.state.epoch,
                        'best_metric': self.trainer.state.best_metric,
                        'best_model_checkpoint': self.trainer.state.best_model_checkpoint,
                        'log_history': self.trainer.state.log_history
                    }, f, indent=2)
            
            # Save system metrics
            if self.system_monitor:
                metrics_file = emergency_dir / 'system_metrics.json'
                with open(metrics_file, 'w') as f:
                    json.dump(self.system_monitor.log_metrics(), f, indent=2)
            
            # Save current progress
            if hasattr(self.trainer, 'state'):
                self.save_progress(
                    self.trainer.state.global_step,
                    self.trainer.state.epoch,
                    getattr(self.trainer.state, 'log_history', [{}])[-1].get('loss', None) 
                    if self.trainer.state.log_history else None
                )
            
            logger.info(f"Emergency save completed: {emergency_dir}")
            
        except Exception as e:
            logger.error(f"Emergency save failed: {e}")
    
    def create_backup(self):
        """Enhanced backup creation with compression"""
        if not self.trainer:
            return
        
        try:
            timestamp = int(time.time())
            backup_dir = self.backup_dir / f'backup_{timestamp}'
            backup_dir.mkdir(exist_ok=True)
            
            # Copy latest checkpoint
            output_dir = Path(self.trainer.args.output_dir)
            for item in output_dir.iterdir():
                if item.name.startswith('checkpoint-'):
                    if item.is_dir():
                        shutil.copytree(str(item), str(backup_dir / item.name))
                    else:
                        shutil.copy2(str(item), str(backup_dir / item.name))
            
            # Save backup metadata
            metadata = {
                'timestamp': timestamp,
                'datetime': datetime.now().isoformat(),
                'step': self.trainer.state.global_step if hasattr(self.trainer, 'state') else 0,
                'epoch': self.trainer.state.epoch if hasattr(self.trainer, 'state') else 0
            }
            
            with open(backup_dir / 'backup_metadata.json', 'w') as f:
                json.dump(metadata, f, indent=2)
            
            logger.info(f"Backup created: {backup_dir}")
            
        except Exception as e:
            logger.error(f"Backup creation failed: {e}")
    
    def check_for_resume(self) -> Optional[str]:
        """Enhanced resume checking with validation"""
        progress = self.load_progress()
        if not progress:
            return None
        
        step = progress.get('step', 0)
        logger.info(f"Found previous training progress: Step {step}, Epoch {progress.get('epoch', 0)}")
        
        # Check for latest checkpoint
        checkpoint_path = get_last_checkpoint(self.args.output_dir)
        if checkpoint_path:
            logger.info(f"Resuming from checkpoint: {checkpoint_path}")
            return checkpoint_path
        else:
            logger.info("No valid checkpoint found, starting fresh training")
            return None
    
    def cleanup_old_backups(self, keep_count: int = 5):
        """Clean up old backups to save disk space"""
        backup_dirs = sorted(self.backup_dir.glob('backup_*'), key=lambda x: x.stat().st_mtime)
        if len(backup_dirs) > keep_count:
            for old_backup in backup_dirs[:-keep_count]:
                try:
                    shutil.rmtree(str(old_backup))
                    logger.info(f"Removed old backup: {old_backup}")
                except Exception as e:
                    logger.warning(f"Failed to remove old backup {old_backup}: {e}")

@contextmanager
def memory_tracker():
    """Context manager to track memory usage"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        start_memory = torch.cuda.memory_allocated()
    
    try:
        yield
    finally:
        if torch.cuda.is_available():
            end_memory = torch.cuda.memory_allocated()
            logger.info(f"Memory usage: {end_memory / 1024**3:.2f} GB")
            torch.cuda.empty_cache()

def optimize_for_training():
    """Optimize system for training"""
    # PyTorch optimizations
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    
    # Set memory fraction if using multiple GPUs
    if torch.cuda.device_count() > 1:
        for i in range(torch.cuda.device_count()):
            torch.cuda.set_per_process_memory_fraction(0.9, i)
    
    # Optimize CPU settings
    if PSUTIL_AVAILABLE:
        torch.set_num_threads(min(8, psutil.cpu_count()))
    else:
        torch.set_num_threads(4)  # Default fallback

def create_advanced_tokenizer():
    """Create enhanced tokenizer with code-specific special tokens - NO LENGTH LIMITS"""
    tokenizer = GPT2TokenizerFast.from_pretrained('gpt2')
    tokenizer.pad_token = tokenizer.eos_token
    
    # Remove any length limits
    tokenizer.model_max_length = None  # NO LENGTH LIMIT
    
    # Add code-specific special tokens
    special_tokens = {
        'additional_special_tokens': [
            '<|endoftext|>', 
            '<|pad|>', 
            '<|unk|>',
            '<|code_start|>',      # Marks beginning of code block
            '<|code_end|>',        # Marks end of code block
            '<|typescript|>',      # TypeScript code marker
            '<|javascript|>',      # JavaScript code marker
            '<|python|>',          # Python code marker
            '<|java|>',            # Java code marker
            '<|cpp|>',             # C++ code marker
            '<|csharp|>',          # C# code marker
            '<|go|>',              # Go code marker
            '<|rust|>',            # Rust code marker
            '<|php|>',             # PHP code marker
            '<|ruby|>',            # Ruby code marker
            '<|swift|>',           # Swift code marker
            '<|kotlin|>',          # Kotlin code marker
            '<|scala|>',           # Scala code marker
            '<|r|>',               # R code marker
            '<|matlab|>',          # MATLAB code marker
            '<|sql|>',             # SQL code marker
            '<|html|>',            # HTML code marker
            '<|css|>',             # CSS code marker
            '<|bash|>',            # Bash/Shell code marker
            '<|powershell|>',      # PowerShell code marker
            '<|yaml|>',            # YAML code marker
            '<|json|>',            # JSON code marker
            '<|xml|>',             # XML code marker
            '<|markdown|>',        # Markdown code marker
            '<|inline|>',          # Inline code marker
            '<|comment_start|>',   # Start of comment block
            '<|comment_end|>',     # End of comment block
            '<|function_start|>',  # Start of function definition
            '<|function_end|>',    # End of function definition
            '<|class_start|>',     # Start of class definition
            '<|class_end|>',       # End of class definition
            '<|import_start|>',    # Start of import statements
            '<|import_end|>',     # End of import statements
        ]
    }
    tokenizer.add_special_tokens(special_tokens)
    
    logger.info(f"Advanced tokenizer created with {len(tokenizer)} tokens")
    logger.info(f"Model max length: {tokenizer.model_max_length} (None = unlimited)")
    
    return tokenizer

def detect_code_blocks(text):
    """Detect and mark code blocks in text with enhanced language detection"""
    import re
    
    processed_text = text
    
    # First, handle the specific format from your data collector
    # Look for the exact markers: "CODE CONTENT:" and "END OF CODE"
    if "CODE CONTENT:" in text and "END OF CODE" in text:
        # This is a structured code file from your collector
        # Extract metadata from the header
        metadata_pattern = r'Programming Language: (\w+)\nFile: ([^\n]+)\nGenerated by: ([^\n]+)'
        metadata_match = re.search(metadata_pattern, text)
        
        if metadata_match:
            language = metadata_match.group(1).lower()
            filename = metadata_match.group(2)
            generator = metadata_match.group(3)
        else:
            # Fallback if metadata is not in expected format
            language = 'text'
            filename = 'unknown'
            generator = 'unknown'
        
        # Extract the code content using the exact markers
        code_start_marker = "CODE CONTENT:\n"
        code_end_marker = "\nEND OF CODE"
        
        start_pos = text.find(code_start_marker)
        end_pos = text.find(code_end_marker)
        
        if start_pos != -1 and end_pos != -1:
            # Extract everything between "CODE CONTENT:" and "END OF CODE"
            code_start = start_pos + len(code_start_marker)
            code_content = text[code_start:end_pos]
            
            # Map common language variations to our tokenizer tokens
            language_mapping = {
                'typescript': 'typescript',
                'javascript': 'javascript',
                'js': 'javascript',
                'ts': 'typescript',
                'python': 'python',
                'py': 'python',
                'java': 'java',
                'cpp': 'cpp',
                'c++': 'cpp',
                'c': 'cpp',
                'csharp': 'csharp',
                'cs': 'csharp',
                'go': 'go',
                'rust': 'rust',
                'rs': 'rust',
                'php': 'php',
                'ruby': 'ruby',
                'rb': 'ruby',
                'swift': 'swift',
                'kotlin': 'kotlin',
                'kt': 'kotlin',
                'scala': 'scala',
                'r': 'r',
                'matlab': 'matlab',
                'sql': 'sql',
                'html': 'html',
                'css': 'css',
                'bash': 'bash',
                'shell': 'bash',
                'sh': 'bash',
                'powershell': 'powershell',
                'ps1': 'powershell',
                'yaml': 'yaml',
                'yml': 'yaml',
                'json': 'json',
                'xml': 'xml',
                'markdown': 'markdown',
                'md': 'markdown',
            }
            
            mapped_language = language_mapping.get(language, 'text')
            
            # Format the processed text with metadata and code markers
            processed_text = f"<|code_start|><|{mapped_language}|>"
            processed_text += f"File: {filename}\n"
            processed_text += f"Language: {language}\n"
            processed_text += f"Generated by: {generator}\n\n"
            processed_text += code_content
            processed_text += "<|code_end|>"
            
            return processed_text
    
    # Handle traditional markdown code blocks
    def replace_markdown_code(match):
        lang = match.group(1) or 'text'
        code = match.group(2)
        
        # Map language to our tokenizer tokens
        language_mapping = {
            'typescript': 'typescript',
            'javascript': 'javascript',
            'js': 'javascript',
            'ts': 'typescript',
            'python': 'python',
            'py': 'python',
            'java': 'java',
            'cpp': 'cpp',
            'c++': 'cpp',
            'c': 'cpp',
            'csharp': 'csharp',
            'cs': 'csharp',
            'go': 'go',
            'rust': 'rust',
            'rs': 'rust',
            'php': 'php',
            'ruby': 'ruby',
            'rb': 'ruby',
            'swift': 'swift',
            'kotlin': 'kotlin',
            'kt': 'kotlin',
            'scala': 'scala',
            'r': 'r',
            'matlab': 'matlab',
            'sql': 'sql',
            'html': 'html',
            'css': 'css',
            'bash': 'bash',
            'shell': 'bash',
            'sh': 'bash',
            'powershell': 'powershell',
            'ps1': 'powershell',
            'yaml': 'yaml',
            'yml': 'yaml',
            'json': 'json',
            'xml': 'xml',
            'markdown': 'markdown',
            'md': 'markdown',
        }
        
        mapped_language = language_mapping.get(lang.lower(), 'text')
        return f'<|code_start|><|{mapped_language}|>{code}<|code_end|>'
    
    processed_text = re.sub(r'```(\w+)?\n(.*?)```', replace_markdown_code, processed_text, flags=re.DOTALL)
    
    # Process inline code
    def replace_inline_code(match):
        code = match.group(1)
        return f'<|code_start|><|inline|>{code}<|code_end|>'
    
    processed_text = re.sub(r'`([^`]+)`', replace_inline_code, processed_text)
    
    # Detect code patterns in regular text (fallback)
    # This helps catch code that wasn't properly marked
    code_patterns = [
        # TypeScript/JavaScript patterns
        (r'\b(import|export|const|let|var|function|class|interface|type|enum|namespace|declare|async|await|=>)\b', 'typescript'),
        # Angular/React patterns
        (r'\b(@Component|@Injectable|@Input|@Output|@ViewChild|useState|useEffect|useRef|React\.)\b', 'typescript'),
        # Python patterns
        (r'\b(def|class|import|from|if|for|while|try|except|with|async|await|lambda|yield|raise)\b', 'python'),
        # Java patterns
        (r'\b(public|private|protected|static|final|class|interface|extends|implements|throws|synchronized)\b', 'java'),
        # C++ patterns
        (r'\b(#include|std::|cout|cin|endl|namespace|template|typename|const|virtual|override)\b', 'cpp'),
        # SQL patterns
        (r'\b(SELECT|INSERT|UPDATE|DELETE|CREATE|DROP|ALTER|FROM|WHERE|JOIN|GROUP BY|ORDER BY|UNION|HAVING)\b', 'sql'),
        # HTML patterns
        (r'<[^>]+>', 'html'),
        # CSS patterns
        (r'\{[^}]*\}', 'css'),
    ]
    
    # Only apply pattern detection if no code blocks were found
    if '<|code_start|>' not in processed_text:
        for pattern, lang in code_patterns:
            # Look for significant code patterns
            if re.search(pattern, processed_text, re.IGNORECASE):
                # Wrap the entire text in code markers if it appears to be code
                if len(re.findall(pattern, processed_text, re.IGNORECASE)) > 2:  # Multiple occurrences
                    processed_text = f'<|code_start|><|{lang}|>{processed_text}<|code_end|>'
                    break
    
    return processed_text

# Top-level map functions for pickling with multiprocessing/Windows

def map_preprocess_function(examples):
    texts = examples['text']
    if isinstance(texts, str):
        texts = [texts]
    processed_texts = []
    for text in texts:
        if text and text.strip():
            processed_text = detect_code_blocks(text)
            processed_texts.append(processed_text)
        else:
            processed_texts.append("")
    return {'processed_text': processed_texts}


def make_map_tokenize_function(tokenizer):
    def _fn(examples):
        texts = examples.get('processed_text', examples.get('text', []))
        if isinstance(texts, str):
            texts = [texts]
        try:
            tokenized = tokenizer(
                texts,
                add_special_tokens=True,
                truncation=False,
                padding=False,
                return_attention_mask=False,
            )
            input_ids = tokenized['input_ids']
            # Ensure one list per input; replace empty with eos token to keep shape consistent
            eos_id = getattr(tokenizer, 'eos_token_id', None)
            fixed = []
            for ids in input_ids:
                if not ids:
                    fixed.append([eos_id] if eos_id is not None else [])
                else:
                    fixed.append(ids)
            return {'input_ids': fixed}
        except Exception:
            # Fallback: return empty ids for each input to keep lengths aligned
            return {'input_ids': [[] for _ in texts]}
    return _fn


def make_map_group_texts(block_size: int, stride: int = 0):
    """Group token ids into fixed-size blocks.

    Guarantees at least one block by padding when total_length < block_size.
    This avoids empty datasets that can cause num_samples=0 errors in samplers.
    """
    step = block_size - stride if 0 < stride < block_size else block_size
    def _group(examples):
        concatenated = list(itertools.chain.from_iterable(examples['input_ids']))
        total_length = len(concatenated)
        if total_length == 0:
            return {'input_ids': [], 'labels': [], 'attention_mask': []}
        if total_length < block_size:
            # Pad to one full block using the last token (fallback to 0 if needed)
            pad_token = concatenated[-1] if total_length > 0 else 0
            padded = concatenated + [pad_token] * (block_size - total_length)
            return {
                'input_ids': [padded],
                'attention_mask': [[1] * block_size],
                'labels': [padded.copy()],
            }
        max_start = total_length - block_size
        starts = list(range(0, max_start + 1, step))
        input_ids = [concatenated[i:i+block_size] for i in starts]
        attention_mask = [[1]*block_size for _ in input_ids]
        labels = [seq.copy() for seq in input_ids]
        return {'input_ids': input_ids, 'attention_mask': attention_mask, 'labels': labels}
    return _group

def preprocess_dataset(dataset: Dataset, tokenizer, args) -> DatasetDict:
    """Enhanced dataset preprocessing with code detection and marking - NO FILE LIMITS"""
    from datasets import IterableDataset as HFIterable
    from datasets import DatasetDict as HFDatasetDict
    from datasets import IterableDatasetDict as HFIterableDict

    # Unwrap dict-like datasets to a single split
    if isinstance(dataset, (HFDatasetDict, HFIterableDict)):
        dataset = dataset['train'] if 'train' in dataset else (dataset['data'] if 'data' in dataset else next(iter(dataset.values())))

    tokenize_function = make_map_tokenize_function(tokenizer)
    group_fn = make_map_group_texts(int(args.block_size), int(getattr(args, 'grouping_stride', 0) or 0))

    # Streaming-aware processing
    if isinstance(dataset, HFIterable):
        logger.info("Preprocessing in streaming mode (IterableDataset)")
        val_samples = max(1, int(getattr(args, 'val_stream_samples', 10000)))
        logger.info(f"Using {val_samples} samples for validation (streaming)")

        eval_stream = dataset.take(val_samples)
        train_stream = dataset.skip(val_samples)

        # Preprocess
        processed_train = train_stream.map(map_preprocess_function, batched=True, batch_size=args.tokenization_batch_size)
        processed_eval = eval_stream.map(map_preprocess_function, batched=True, batch_size=args.tokenization_batch_size)

        # Tokenize
        tokenized_train = processed_train.map(tokenize_function, batched=True, batch_size=args.tokenization_batch_size)
        tokenized_eval = processed_eval.map(tokenize_function, batched=True, batch_size=args.tokenization_batch_size)

        # Filter out empty input_ids to avoid grouping issues
        def _filter_empty(batch):
            ids = batch.get('input_ids', [])
            return len(ids) > 0 and all(isinstance(x, int) for x in ids) and len(batch['input_ids']) > 0
        # Ensure at least one token per example; drop truly empty
        tokenized_train = tokenized_train.filter(lambda ex: isinstance(ex.get('input_ids', []), list) and len(ex['input_ids']) > 0)
        tokenized_eval = tokenized_eval.filter(lambda ex: isinstance(ex.get('input_ids', []), list) and len(ex['input_ids']) > 0)

        # Remove raw text columns to keep schema simple
        def _remove_cols(batch):
            return {'input_ids': batch['input_ids']}
        tokenized_train = tokenized_train.map(_remove_cols)
        tokenized_eval = tokenized_eval.map(_remove_cols)

        # Group into blocks
        lm_train = tokenized_train.map(group_fn, batched=True, batch_size=1000)
        lm_eval = tokenized_eval.map(group_fn, batched=True, batch_size=1000)

        # Final safeguard: if grouping produced empty datasets, fallback to small pad-based batches
        try:
            first = next(iter(lm_train))
        except StopIteration:
            logger.warning("Grouped streaming train dataset is empty; injecting a minimal padded batch to avoid num_samples=0")
            lm_train = tokenized_train.take(1).map(group_fn, batched=True, batch_size=1)
        try:
            first = next(iter(lm_eval))
        except StopIteration:
            logger.warning("Grouped streaming eval dataset is empty; injecting a minimal padded batch")
            lm_eval = tokenized_eval.take(1).map(group_fn, batched=True, batch_size=1)

        return DatasetDict({'train': lm_train, 'validation': lm_eval})

    # Non-streaming path
    # If dataset has fewer than 2 examples, avoid creating an empty split
    try:
        dataset_length = len(dataset)
    except Exception:
        dataset_length = None

    if dataset_length is not None and dataset_length < 2:
        logger.warning("Dataset has fewer than 2 samples; using 1 for train and 0 for validation")
        dataset_split = {'train': dataset}
        empty_eval = Dataset.from_dict({'text': []})
        dataset_split['test'] = empty_eval
    else:
        dataset_split = dataset.train_test_split(
            test_size=args.val_split, 
            seed=args.seed,
            shuffle=True
        )
    
    logger.info("Preprocessing training dataset with code detection...")
    processed_train = dataset_split['train'].map(
        map_preprocess_function,
        batched=True,
        batch_size=args.tokenization_batch_size,
        num_proc=min(8, os.cpu_count() or 1),
        desc="Preprocessing training data",
        load_from_cache_file=False
    )
    
    logger.info("Preprocessing validation dataset with code detection...")
    processed_eval = dataset_split['test'].map(
        map_preprocess_function,
        batched=True,
        batch_size=args.tokenization_batch_size,
        num_proc=min(8, os.cpu_count() or 1),
        desc="Preprocessing validation data",
        load_from_cache_file=False
    )
    
    logger.info("Tokenizing training dataset...")
    tokenized_train = processed_train.map(
        tokenize_function,
        batched=True,
        batch_size=args.tokenization_batch_size,
        remove_columns=[col for col in processed_train.column_names if col != 'input_ids'],
        num_proc=min(8, os.cpu_count() or 1),
        desc="Tokenizing training data",
        load_from_cache_file=False
    )
    
    logger.info("Tokenizing validation dataset...")
    tokenized_eval = processed_eval.map(
        tokenize_function,
        batched=True,
        batch_size=args.tokenization_batch_size,
        remove_columns=[col for col in processed_eval.column_names if col != 'input_ids'],
        num_proc=min(8, os.cpu_count() or 1),
        desc="Tokenizing validation data",
        load_from_cache_file=False
    )
    
    logger.info("Grouping tokenized training data into blocks...")
    lm_train = tokenized_train.map(
        group_fn,
        batched=True,
        batch_size=1000,
        desc="Grouping training sequences"
    )
    logger.info("Grouping tokenized validation data into blocks...")
    lm_eval = tokenized_eval.map(
        group_fn,
        batched=True,
        batch_size=1000,
        desc="Grouping validation sequences"
    )

    # Ensure columns are exactly what Trainer expects
    keep_cols = ['input_ids', 'attention_mask', 'labels']
    def _keep_only(batch):
        return {k: batch[k] for k in keep_cols if k in batch}
    try:
        lm_train = lm_train.map(_keep_only, batched=False)
        lm_eval = lm_eval.map(_keep_only, batched=False)
    except Exception:
        pass

    # Safeguard: ensure non-empty splits to avoid num_samples=0 with RandomSampler
    def _ensure_non_empty(ds, name):
        try:
            next(iter(ds))
            return ds
        except StopIteration:
            logger.warning(f"{name} split is empty after grouping; injecting a minimal padded batch")
            # Create a tiny dataset with one block filled with EOS (or 0)
            eos_id = tokenizer.eos_token_id or 0
            return Dataset.from_dict({
                'input_ids': [[eos_id] * int(args.block_size)],
                'attention_mask': [[1] * int(args.block_size)],
                'labels': [[eos_id] * int(args.block_size)]
            })

    lm_train = _ensure_non_empty(lm_train, 'Train')
    lm_eval = _ensure_non_empty(lm_eval, 'Validation')
    
    return DatasetDict({
        'train': lm_train,
        'validation': lm_eval
    })

def create_advanced_model(tokenizer, args):
    """Create enhanced model with optimizations"""
    # Load base model
    model = GPT2LMHeadModel.from_pretrained('gpt2')
    
    # Resize embeddings to match tokenizer
    model.resize_token_embeddings(len(tokenizer))
    
    # Model optimizations
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    
    # Move to GPU if available
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    return model

def create_advanced_training_args(args) -> TrainingArguments:
    """Create enhanced training arguments with unlimited processing capabilities"""
    
    # Set memory optimizations
    if args.max_memory_usage != '0':
        os.environ['PYTORCH_CUDA_ALLOC_CONF'] = f'max_split_size_mb:{args.max_memory_usage}'
    
    # Enable gradient checkpointing for large models
    if args.gradient_checkpointing:
        logger.info("Gradient checkpointing enabled for memory optimization")
    
    # Build kwargs superset, then filter to supported keys by this transformers version
    kwargs = dict(
        output_dir=args.output_dir,
        overwrite_output_dir=True,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        warmup_ratio=args.warmup_ratio,
        max_grad_norm=args.max_grad_norm,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        eval_steps=args.eval_steps,
        evaluation_strategy="steps",
        save_strategy="steps",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        prediction_loss_only=True,
        remove_unused_columns=False,
        dataloader_num_workers=args.num_workers,
        dataloader_pin_memory=True,
        fp16=args.fp16,
        bf16=args.bf16,
        gradient_checkpointing=args.gradient_checkpointing,
        group_by_length=args.group_by_length,
        torch_compile=args.torch_compile,
        report_to=["wandb"] if args.use_wandb else [],
        run_name=f"ethicalgpt_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        auto_find_batch_size=False,
        dataloader_drop_last=False,
        max_steps=args.max_steps if args.max_steps and args.max_steps > 0 else None,
        # These are only valid when num_workers > 1
        dataloader_prefetch_factor=2,
        dataloader_persistent_workers=True,
    )

    # If not using multiple workers, drop/adjust worker-related args to avoid runtime ValueError
    if args.num_workers is None or args.num_workers <= 1:
        kwargs.pop('dataloader_prefetch_factor', None)
        kwargs['dataloader_persistent_workers'] = False

    supported = set(inspect.signature(TrainingArguments.__init__).parameters.keys())
    # __init__ first param is self; keep others
    if 'self' in supported:
        supported.remove('self')

    # If evaluation_strategy is supported, ensure it is 'steps' to match save_strategy
    if 'evaluation_strategy' in supported:
        kwargs['evaluation_strategy'] = 'steps'
    
    filtered_kwargs = {k: v for k, v in kwargs.items() if k in supported}

    # If evaluation_strategy not supported but load_best_model_at_end would be set, disable it to avoid mismatch
    if 'evaluation_strategy' not in supported and filtered_kwargs.get('load_best_model_at_end', False):
        logger.info("TrainingArguments: 'evaluation_strategy' not supported; disabling load_best_model_at_end to avoid mismatch with save strategy")
        filtered_kwargs['load_best_model_at_end'] = False
        # Also drop keys tied to best model if present
        if 'metric_for_best_model' in filtered_kwargs:
            filtered_kwargs.pop('metric_for_best_model')
        if 'greater_is_better' in filtered_kwargs:
            filtered_kwargs.pop('greater_is_better')

    # Log removed keys for visibility
    removed = [k for k in kwargs.keys() if k not in filtered_kwargs]
    if removed:
        logger.info(f"TrainingArguments: ignoring unsupported keys {removed}")

    training_args = TrainingArguments(**filtered_kwargs)
    
    return training_args

def load_multi_source_dataset(args):
    """Load and balance multiple data sources simultaneously"""
    logger.info("=== Loading Multi-Source Dataset ===")
    
    # Define data sources and their configurations with custom weights
    data_sources = {
        'wikipedia': {
            'path': args.wikipedia_dir,
            'weight': args.wikipedia_weight,  # Use custom weight from args
            'type': 'text',
            'description': 'Wikipedia articles'
        },
        'code_examples': {
            'path': args.code_dir,
            'weight': args.code_weight,  # Use custom weight from args
            'type': 'code',
            'description': 'Code examples with CODE CONTENT markers'
        },
        'gutenberg': {
            'path': args.gutenberg_dir,
            'weight': args.gutenberg_weight,  # Use custom weight from args
            'type': 'text',
            'description': 'Gutenberg books'
        }
    }
    
    # Validate weights sum to approximately 1.0
    total_weight = sum(config['weight'] for config in data_sources.values())
    if abs(total_weight - 1.0) > 0.01:
        logger.warning(f"Data source weights sum to {total_weight:.3f}, normalizing to 1.0")
        # Normalize weights
        for config in data_sources.values():
            config['weight'] /= total_weight
    
    logger.info("Data source weights:")
    for source, config in data_sources.items():
        logger.info(f"  {source}: {config['weight']:.3f} ({config['weight']*100:.1f}%)")
    
    # Collect all datasets
    all_datasets = []
    source_stats = {}
    
    for source_name, config in data_sources.items():
        source_path = config['path']
        logger.info(f"Loading {config['description']} from {source_path}...")
        
        if not os.path.exists(source_path):
            logger.warning(f"Source path not found: {source_path}")
            continue
            
        # Load dataset from this source
        try:
            if os.path.isdir(source_path):
                # Directory with multiple files
                dataset = load_dataset('text', data_files=f"{source_path}/**/*.txt", 
                                     streaming=args.streaming)['train']
            else:
                # Single file
                dataset = load_dataset('text', data_files=source_path, 
                                     streaming=args.streaming)['train']
            
            # Add source metadata
            def add_source_metadata(example):
                example['source'] = source_name
                example['source_type'] = config['type']
                return example
            
            dataset = dataset.map(add_source_metadata)
            
            # Get dataset size (avoid consuming stream)
            if not args.streaming:
                dataset_size = len(dataset)
            else:
                dataset_size = -1  # unknown in streaming mode
            
            source_stats[source_name] = {
                'size': dataset_size,
                'type': config['type'],
                'weight': config['weight']
            }
            
            all_datasets.append(dataset)
            if dataset_size == -1:
                logger.info(f"Loaded {source_name}: streaming dataset (size unknown)")
            else:
                logger.info(f"Loaded {source_name}: {dataset_size:,} examples")
            
        except Exception as e:
            logger.error(f"Failed to load {source_name}: {e}")
            continue
    
    if not all_datasets:
        logger.error("No datasets loaded successfully!")
        sys.exit(1)
    
    # Balance and combine datasets
    logger.info("Balancing datasets across sources...")
    balanced_dataset = balance_datasets(all_datasets, source_stats, args)
    
    logger.info("=== Multi-Source Dataset Summary ===")
    for source, stats in source_stats.items():
        size_str = ("streaming" if stats['size'] == -1 else f"{stats['size']:,}")
        logger.info(f"{source}: {size_str} examples ({stats['weight']*100:.1f}% weight)")
    
    return balanced_dataset, source_stats


def balance_datasets(datasets, source_stats, args):
    """Balance datasets according to their weights and combine them"""
    
    # Streaming mode: interleave by weights directly
    if getattr(args, 'streaming', False):
        logger.info("Streaming mode: interleaving datasets by weight")
        return interleave_datasets(datasets, source_stats)
    
    # Non-streaming: sample and concatenate
    total_weight = sum(stats['weight'] for stats in source_stats.values())
    target_samples_per_source = {}
    
    # Determine the minimum dataset size to avoid over-sampling
    min_size = min(stats['size'] for stats in source_stats.values() if stats['size'] is not None and stats['size'] >= 0)
    
    for source, stats in source_stats.items():
        # Calculate target size based on weight, but don't exceed actual size
        target_size = int(min_size * (stats['weight'] / total_weight))
        target_size = min(target_size, stats['size'])  # Don't exceed actual size
        target_samples_per_source[source] = target_size
    
    # Sample from each dataset according to target sizes
    balanced_datasets = []
    
    for i, dataset in enumerate(datasets):
        source_name = list(source_stats.keys())[i]
        target_size = target_samples_per_source[source_name]
        
        # For non-streaming, use select() to sample
        if len(dataset) > target_size:
            # Random sampling
            indices = torch.randperm(len(dataset))[:target_size].tolist()
            sampled_dataset = dataset.select(indices)
        else:
            # Use all available data
            sampled_dataset = dataset
        
        balanced_datasets.append(sampled_dataset)
        logger.info(f"Sampled {source_name}: {len(sampled_dataset):,} examples")
    
    # Concatenate
    combined_dataset = concatenate_datasets(balanced_datasets)
    
    # Shuffle the combined dataset
    combined_dataset = combined_dataset.shuffle(seed=args.seed)
    
    logger.info(f"Combined dataset size: {len(combined_dataset):,} examples")
    return combined_dataset

def interleave_datasets(datasets, source_stats):
    """Interleave streaming datasets according to their weights"""
    from datasets import interleave_datasets
    
    # Create probability distribution based on weights
    probabilities = [source_stats[list(source_stats.keys())[i]]['weight'] 
                    for i in range(len(datasets))]
    
    # Normalize probabilities
    total_prob = sum(probabilities)
    probabilities = [p / total_prob for p in probabilities]
    
    logger.info(f"Interleaving with probabilities: {probabilities}")
    
    return interleave_datasets(
        datasets,
        probabilities=probabilities,
        seed=42
    )

def concatenate_datasets(datasets):
    """Concatenate non-streaming datasets"""
    from datasets import concatenate_datasets
    
    return concatenate_datasets(datasets)

class TrainingMetricsCallback(TrainerCallback):
    def __init__(self):
        self.step_tokens = 0
        self.last_time = time.time()
        self.seen_tokens = 0
    
    def on_train_begin(self, args, state, control, **kwargs):
        self.last_time = time.time()
        self.seen_tokens = 0
    
    def on_step_end(self, args, state, control, **kwargs):
        # Estimate tokens/sec based on batch size and block size
        per_device = args.per_device_train_batch_size
        world_size = int(os.environ.get('WORLD_SIZE', '1'))
        block_size = getattr(args, 'block_size', 1024)
        effective_bs = per_device * world_size * args.gradient_accumulation_steps
        tokens_this_update = effective_bs * block_size
        self.seen_tokens += tokens_this_update
        now = time.time()
        dt = now - self.last_time
        if dt >= 1.0:
            tokens_per_sec = self.seen_tokens / dt
            logger.info(f"Throughput: {tokens_per_sec:,.0f} tokens/sec (approx)")
            if WANDB_AVAILABLE and wandb.run is not None:
                wandb.log({'tokens_per_sec': tokens_per_sec, 'global_step': state.global_step})
            self.last_time = now
            self.seen_tokens = 0
        return control

def main():
    parser = argparse.ArgumentParser(description="Enhanced GPT-2 Training Script for EthicalGPT")
    
    # Data source parameters
    parser.add_argument('--train_file', type=str, default=None, help='Path to single training text file (legacy)')
    parser.add_argument('--train_glob', type=str, default=None, help='Glob pattern for many training files, e.g. shards/dataset-*.txt')
    parser.add_argument('--train_dir', type=str, default=None, help='Directory containing many .txt files to load recursively')
    parser.add_argument('--multi_source', action='store_true', help='Enable multi-source training')
    parser.add_argument('--wikipedia_dir', type=str, default='data/wikipedia', help='Directory containing Wikipedia articles')
    parser.add_argument('--code_dir', type=str, default='data/code_examples', help='Directory containing code examples')
    parser.add_argument('--gutenberg_dir', type=str, default='data/gutenberg', help='Directory containing Gutenberg books')
    
    # Data source weights (for balancing)
    parser.add_argument('--wikipedia_weight', type=float, default=0.4, help='Weight for Wikipedia articles (0.0-1.0)')
    parser.add_argument('--code_weight', type=float, default=0.5, help='Weight for code examples (0.0-1.0)')
    parser.add_argument('--gutenberg_weight', type=float, default=0.1, help='Weight for Gutenberg books (0.0-1.0)')
    
    # Basic training parameters
    parser.add_argument('--output_dir', type=str, default='./gpt2-ethicalgpt', help='Directory to save model')
    parser.add_argument('--epochs', type=int, default=3, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size per device')
    parser.add_argument('--gradient_accumulation_steps', type=int, default=4, help='Gradient accumulation steps')
    parser.add_argument('--block_size', type=int, default=2048, help='Block size (context window) - increased for large files')
    parser.add_argument('--val_split', type=float, default=0.01, help='Fraction of data for validation')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    
    # Advanced training parameters
    parser.add_argument('--learning_rate', type=float, default=5e-5, help='Learning rate')
    parser.add_argument('--warmup_steps', type=int, default=100, help='Warmup steps')
    parser.add_argument('--warmup_ratio', type=float, default=0.1, help='Warmup ratio')
    parser.add_argument('--weight_decay', type=float, default=0.01, help='Weight decay')
    parser.add_argument('--max_grad_norm', type=float, default=1.0, help='Max gradient norm')
    parser.add_argument('--optimizer', type=str, default='adamw_torch', help='Optimizer')
    parser.add_argument('--lr_scheduler', type=str, default='linear', help='Learning rate scheduler')
    
    # Autosave parameters
    parser.add_argument('--resume', action='store_true', help='Resume from last checkpoint')
    parser.add_argument('--save_steps', type=int, default=2000, help='Save checkpoint every N steps')
    parser.add_argument('--backup_interval', type=int, default=5000, help='Create backup every N steps')
    parser.add_argument('--eval_steps', type=int, default=2000, help='Evaluate every N steps')
    parser.add_argument('--logging_steps', type=int, default=200, help='Log every N steps')
    parser.add_argument('--progress_save_interval', type=int, default=100, help='Save progress every N steps')
    parser.add_argument('--tokenization_batch_size', type=int, default=50000, help='Tokenization batch size - increased for large datasets')
    
    # Performance optimizations
    parser.add_argument('--fp16', action='store_true', help='Enable FP16 training')
    parser.add_argument('--bf16', action='store_true', help='Enable BF16 training')
    parser.add_argument('--gradient_checkpointing', action='store_true', help='Enable gradient checkpointing')
    parser.add_argument('--group_by_length', action='store_true', help='Group sequences by length')
    parser.add_argument('--torch_compile', action='store_true', help='Enable torch.compile')
    
    # Memory and processing optimizations for large datasets
    parser.add_argument('--max_memory_usage', type=str, default='0', help='Max memory usage (0 = unlimited)')
    parser.add_argument('--disable_cache', action='store_true', help='Disable dataset caching to save memory')
    parser.add_argument('--streaming', action='store_true', help='Use streaming for very large datasets')
    parser.add_argument('--num_workers', type=int, default=8, help='Number of workers for data loading')
    
    # Monitoring
    parser.add_argument('--use_wandb', action='store_true', help='Enable Weights & Biases logging')
    parser.add_argument('--wandb_project', type=str, default='ethicalgpt', help='WandB project name')
    parser.add_argument('--wandb_entity', type=str, default=None, help='WandB entity')
    
    # Additional grouping/metrics options
    parser.add_argument('--grouping_stride', type=int, default=0, help='Stride overlap when grouping sequences (0 = no overlap)')
    parser.add_argument('--log_throughput', action='store_true', help='Log tokens/sec throughput during training')
    parser.add_argument('--val_stream_samples', type=int, default=10000, help='Number of samples to reserve for validation in streaming mode')
    parser.add_argument('--max_steps', type=int, default=0, help='Total training steps (required for streaming/IterableDataset)')
    # Remote/GPU host integration
    parser.add_argument('--remote_api_key', type=str, default=None, help='Remote GPU provider API key (e.g., Runpod)')
    parser.add_argument('--remote_endpoint', type=str, default=None, help='Remote GPU endpoint or job ID')
    parser.add_argument('--stream_max_steps', type=int, default=50000, help='Default max steps to use when streaming and --max_steps not provided')
    
    args = parser.parse_args()
    
    # Ensure absolute paths
    args.train_file = os.path.abspath(args.train_file)
    args.output_dir = os.path.abspath(args.output_dir)
    
    # Initialize system
    set_seed(args.seed)
    optimize_for_training()
    
    # Initialize wandb if requested
    if args.use_wandb:
        if WANDB_AVAILABLE:
            wandb.init(
                project=args.wandb_project,
                entity=args.wandb_entity,
                config=vars(args),
                name=f"ethicalgpt_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            )
        else:
            logger.warning("Weights & Biases requested but not available. Disabling wandb logging.")
            args.use_wandb = False
    
    # Initialize autosave trainer
    auto_trainer = AdvancedAutoSaveTrainer(args)
    
    logger.info("=== Enhanced EthicalGPT Training Started ===")
    logger.info(f"Python version: {sys.version}")
    logger.info(f"PyTorch version: {torch.__version__}")
    logger.info(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        logger.info(f"GPU count: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            logger.info(f"GPU {i}: {torch.cuda.get_device_name(i)}")
    
    # Load tokenizer
    with memory_tracker():
        logger.info("Loading tokenizer...")
        tokenizer = create_advanced_tokenizer()
        logger.info(f"Tokenizer loaded. Vocabulary size: {len(tokenizer)}")
    
    # Load and preprocess dataset
    with memory_tracker():
        if args.multi_source:
            logger.info("Using multi-source dataset loading...")
            dataset, source_stats = load_multi_source_dataset(args)
        else:
            # Flexible single-source loaders
            data_files = None
            if args.train_glob:
                # Expand glob into list of files
                from glob import glob
                file_list = glob(args.train_glob, recursive=True)
                if not file_list:
                    logger.error(f"No files matched train_glob: {args.train_glob}")
                    sys.exit(1)
                data_files = {'data': file_list}
                logger.info(f"Found {len(file_list)} files via glob")
            elif args.train_dir:
                # Recursively gather .txt files
                train_dir_abs = os.path.abspath(args.train_dir)
                files = []
                for root, _, fnames in os.walk(train_dir_abs):
                    for fn in fnames:
                        if fn.endswith('.txt'):
                            files.append(os.path.join(root, fn))
                if not files:
                    logger.error(f"No .txt files found under directory: {train_dir_abs}")
                    sys.exit(1)
                data_files = {'data': files}
                logger.info(f"Found {len(files)} .txt files in directory {train_dir_abs}")
            else:
                if not args.train_file:
                    logger.error("One of --train_glob, --train_dir, --train_file or --multi_source must be provided")
                    sys.exit(1)
                logger.info(f"Loading single dataset from {args.train_file}...")
                # Check if file exists and get its size
                if os.path.exists(args.train_file):
                    file_size = os.path.getsize(args.train_file)
                    logger.info(f"Training file size: {file_size / (1024*1024*1024):.2f} GB")
                else:
                    logger.error(f"Training file not found: {args.train_file}")
                    sys.exit(1)
                data_files = {'data': args.train_file}

            # Load via datasets (streaming if requested)
            def unwrap_split(obj):
                if isinstance(obj, (DatasetDict, IterableDatasetDict)):
                    if 'data' in obj:
                        return obj['data']
                    if 'train' in obj:
                        return obj['train']
                    # Fallback: first available split
                    return next(iter(obj.values()))
                return obj

            if args.streaming:
                loaded = load_dataset('text', data_files=data_files, streaming=True)
                dataset = unwrap_split(loaded)
                logger.info("Streaming dataset enabled (IterableDataset)")
            else:
                loaded = load_dataset('text', data_files=data_files)
                dataset = unwrap_split(loaded)
                if not isinstance(dataset, (Dataset, IterableDataset)):
                    dataset = Dataset.from_dict({'text': dataset})
        
            if not args.streaming:
                try:
                    length_hint = len(dataset)
                    logger.info(f"Dataset loaded. Size: {length_hint}")
                except Exception:
                    logger.info("Dataset loaded; size not available")
            else:
                logger.info("Dataset loaded in streaming mode; size unknown")
            source_stats = {'single_source': {'size': (-1 if args.streaming else (len(dataset) if hasattr(dataset, '__len__') else -1)), 'type': 'text', 'weight': 1.0}}

        # Apply memory optimizations if requested
        if args.disable_cache:
            logger.info("Dataset caching disabled for memory optimization")
        
        # Preprocess/tokenize: support IterableDataset by mapping functions directly
        tokenized_datasets = preprocess_dataset(dataset, tokenizer, args)
        logger.info(f"Dataset preprocessing completed")
    
    # If streaming (IterableDataset), ensure max_steps is set for Trainer
    try:
        from datasets import IterableDataset as HFIterable
        train_is_streaming = isinstance(tokenized_datasets['train'], HFIterable)
    except Exception:
        train_is_streaming = False

    if train_is_streaming and (not args.max_steps or args.max_steps <= 0):
        args.max_steps = int(args.stream_max_steps)
        logger.info(f"Streaming train dataset detected; setting max_steps={args.max_steps}")

    if train_is_streaming and getattr(args, 'group_by_length', False):
        logger.info("Streaming dataset detected; disabling group_by_length (not supported for IterableDataset)")
        args.group_by_length = False

    # On Windows, disable worker processes for streaming to avoid pickling nested functions
    if train_is_streaming and sys.platform.startswith('win'):
        if args.num_workers != 0:
            logger.info("Windows + streaming detected; forcing dataloader_num_workers=0 to avoid pickling issues")
        args.num_workers = 0
    
    # Create robust data collator that guarantees a non-None batch with required keys
    from transformers import default_data_collator
    def safe_data_collator(features):
        eos_id = tokenizer.eos_token_id or 0
        block_size = int(args.block_size)

        # Normalize features list
        if features is None:
            features = []
        if not isinstance(features, list):
            features = [features]

        # Drop None/invalid items and keep only required keys
        cleaned = []
        for f in features:
            if f is None:
                continue
            if not isinstance(f, dict):
                continue
            item = {}
            ids = f.get('input_ids')
            am = f.get('attention_mask')
            labels = f.get('labels')

            # Fix input_ids
            if ids is None or (isinstance(ids, list) and len(ids) == 0):
                ids = [eos_id] * block_size
            # Ensure flat list[int]
            if isinstance(ids, list) and len(ids) > 0 and isinstance(ids[0], list):
                # If nested, take first sequence
                ids = ids[0]
            item['input_ids'] = ids

            # Fix attention_mask to match length
            if am is None or (isinstance(am, list) and len(am) == 0):
                am = [1] * len(ids)
            if isinstance(am, list) and len(am) > 0 and isinstance(am[0], list):
                am = am[0]
            if len(am) != len(ids):
                am = [1] * len(ids)
            item['attention_mask'] = am

            # Fix labels
            if labels is None or (isinstance(labels, list) and len(labels) == 0):
                labels = ids
            if isinstance(labels, list) and len(labels) > 0 and isinstance(labels[0], list):
                labels = labels[0]
            if len(labels) != len(ids):
                labels = ids
            item['labels'] = labels

            cleaned.append(item)

        if not cleaned:
            block = [eos_id] * block_size
            return {
                'input_ids': torch.tensor([block], dtype=torch.long),
                'attention_mask': torch.tensor([[1] * block_size], dtype=torch.long),
                'labels': torch.tensor([block], dtype=torch.long),
            }

        collated = default_data_collator(cleaned)
        # Fallback if collator returns None (paranoia)
        if collated is None:
            block = [eos_id] * block_size
            collated = {
                'input_ids': torch.tensor([block], dtype=torch.long),
                'attention_mask': torch.tensor([[1] * block_size], dtype=torch.long),
                'labels': torch.tensor([block], dtype=torch.long),
            }
        return collated
    data_collator = safe_data_collator
    
    # Create model
    with memory_tracker():
        logger.info("Loading GPT-2 model...")
        model = create_advanced_model(tokenizer, args)
        logger.info(f"Model loaded. Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Check for resume
    resume_from_checkpoint = None
    if args.resume:
        resume_from_checkpoint = auto_trainer.check_for_resume()
    
    # Calculate effective batch size
    effective_batch_size = args.batch_size * args.gradient_accumulation_steps
    logger.info(f"Effective batch size: {effective_batch_size} "
               f"(batch_size={args.batch_size} * gradient_accumulation={args.gradient_accumulation_steps})")
    
    # Apply remote configuration if provided (env + info only for now)
    if args.remote_api_key:
        os.environ['ETHICALGPT_REMOTE_API_KEY'] = args.remote_api_key
        logger.info('Remote API key set for GPU provider (masked).')
    if args.remote_endpoint:
        os.environ['ETHICALGPT_REMOTE_ENDPOINT'] = args.remote_endpoint
        logger.info(f"Remote endpoint configured: {args.remote_endpoint}")

    # Create training arguments
    training_args = create_advanced_training_args(args)
    
    # Build callbacks list robustly
    callbacks_list = [
        AdvancedProgressCallback(
            auto_trainer, 
            args.backup_interval,
            args.progress_save_interval,
            auto_trainer.system_monitor
        )
    ]
    if args.log_throughput:
        callbacks_list.append(TrainingMetricsCallback())

    # Only enable early stopping if metric_for_best_model is available and best-model tracking is enabled
    metric_name = getattr(training_args, 'metric_for_best_model', None)
    eval_strategy = getattr(training_args, 'evaluation_strategy', None)
    load_best = getattr(training_args, 'load_best_model_at_end', False)
    if metric_name and load_best and (eval_strategy in (None, 'steps', 'epoch')):
        callbacks_list.append(EarlyStoppingCallback(early_stopping_patience=5))
    else:
        logger.info("EarlyStoppingCallback disabled (missing metric_for_best_model or best-model tracking)")
    
    # Create trainer
    logger.info("Initializing trainer...")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets['train'],
        eval_dataset=tokenized_datasets['validation'],
        data_collator=data_collator,
        callbacks=callbacks_list,
    )
    # Remove None callbacks (safety)
    trainer.callback_handler.callbacks = [cb for cb in trainer.callback_handler.callbacks if cb is not None]
    
    auto_trainer.trainer = trainer
    
    # Training loop with enhanced error handling
    try:
        logger.info("Starting training...")
        train_start = time.time()
        
        # Train the model
        trainer.train(resume_from_checkpoint=resume_from_checkpoint)
        
        training_time = time.time() - train_start
        logger.info(f"Training completed in {timedelta(seconds=int(training_time))}")
        
        # Final save
        trainer.save_model(args.output_dir)
        logger.info(f"Final model saved to {args.output_dir}")
        
        # Create final backup
        auto_trainer.create_backup()
        
        # Final evaluation (skip if eval dataloader would be empty)
        try:
            eval_dl = trainer.get_eval_dataloader()
            # Peek one batch safely
            first_batch = None
            for batch in eval_dl:
                first_batch = batch
                break
            if first_batch is None:
                logger.warning("Evaluation skipped: no batches available in eval dataloader")
            else:
                # Ensure batch is a dict
                if not isinstance(first_batch, dict):
                    logger.warning("Evaluation skipped: first eval batch is not a dict; avoiding NoneType.get crash")
                else:
                    eval_results = trainer.evaluate()
                    logger.info(f"Final evaluation results: {eval_results}")
        except Exception as e:
            logger.warning(f"Evaluation skipped due to error preparing eval dataloader: {e}")
        
        # Cleanup old backups
        auto_trainer.cleanup_old_backups()
        
        # Save final metrics
        final_metrics = {
            'final_eval_loss': eval_results['eval_loss'],
            'final_eval_perplexity': np.exp(eval_results['eval_loss']),
            'total_training_time': training_time,
            'total_steps': trainer.state.global_step if hasattr(trainer, 'state') else 0,
            'best_checkpoint': trainer.state.best_model_checkpoint if hasattr(trainer, 'state') else None
        }
        
        metrics_file = Path(args.output_dir) / 'final_metrics.json'
        with open(metrics_file, 'w') as f:
            json.dump(final_metrics, f, indent=2)
        
        logger.info("=== Training Completed Successfully ===")
        
    except KeyboardInterrupt:
        logger.info("\nTraining interrupted by user. Saving checkpoint...")
        auto_trainer.emergency_save()
        raise
        
    except Exception as e:
        logger.error(f"\nTraining error occurred: {e}")
        logger.error("Attempting emergency save...")
        auto_trainer.emergency_save()
        raise
        
    finally:
        # Cleanup
        if auto_trainer.trainer and hasattr(auto_trainer.trainer, 'state'):
            try:
                auto_trainer.save_progress(
                    auto_trainer.trainer.state.global_step,
                    auto_trainer.trainer.state.epoch
                )
            except Exception as e:
                logger.warning(f"Failed to save final progress: {e}")
        
        # Close wandb
        if args.use_wandb and WANDB_AVAILABLE and wandb.run is not None:
            wandb.finish()
        
        # Cleanup memory
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        logger.info("Training script finished")

if __name__ == '__main__':
    main() 