#!/usr/bin/env python3
"""
Enhanced EthicalGPT Training GUI - ANTI-HANGING EDITION
Features:
- Modern, responsive interface
- Real-time monitoring and metrics
- Advanced configuration options
- Better error handling and validation
- Progress visualization
- System resource monitoring
- 🛡️ ANTI-HANGING PROTECTIONS: Optimized defaults and warnings to prevent training hangs
- 🚀 PRESET CONFIGS: Quick configurations for testing and production
- ⚠️ STREAMING WARNINGS: Alerts about streaming mode risks
"""

import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk
from tkinter import font as tkfont
import threading
import subprocess
import os
import re
import sys
import json
import time
import psutil
from datetime import datetime, timedelta
from pathlib import Path
import queue
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np

# Configuration - Optimized for stability and preventing hanging
DEFAULTS = {
    'train_file': 'D:/ethicalgptproject/dataset.txt',  # Updated path
    'train_glob': '',
    'train_dir': '',
    'output_dir': 'ethicalgpt_model_v1',  # Updated output dir
    'epochs': 3,
    'batch_size': 8,  # Optimized for stability
    'gradient_accumulation_steps': 16,  # Increased for effective batch size
    'block_size': 512,  # Reduced from 2048 to prevent memory issues
    'val_split': 0.005,  # Reduced validation set for faster processing
    'seed': 42,
    'learning_rate': 5e-5,
    'warmup_steps': 500,  # Increased for better convergence
    'warmup_ratio': 0.1,
    'weight_decay': 0.01,
    'max_grad_norm': 1.0,
    'optimizer': 'adamw_torch',
    'lr_scheduler': 'linear',
    'save_steps': 500,  # More frequent saves
    'backup_interval': 1000,  # More frequent backups
    'eval_steps': 500,  # More frequent evaluation
    'logging_steps': 50,  # More frequent logging
    'progress_save_interval': 100,
    'tokenization_batch_size': 1000,  # Reduced from 50000 to prevent hanging
    'max_steps': 10000,  # Added default max steps
    # Multi-source defaults
    'wikipedia_dir': 'data/wikipedia',
    'code_dir': 'data/code_examples',
    'gutenberg_dir': 'data/gutenberg',
    'wikipedia_weight': 0.4,
    'code_weight': 0.5,
    'gutenberg_weight': 0.1,
    # Performance / processing - ANTI-HANGING OPTIMIZATIONS
    'num_workers': 0,  # Changed from 8 to 0 to prevent Windows multiprocessing issues
    'grouping_stride': 0,
    'max_memory_usage': '0',  # string: '0' means unlimited in trainer
    # Remote GPU defaults
    'remote_api_key': '',
    'remote_endpoint': '',
    # Remote SSH (Lambda Cloud) defaults
    'ssh_host': '',
    'ssh_user': 'ubuntu',
    'ssh_key_path': '',
    'remote_project_dir': '~/ethicalgpt',
    'remote_python': 'python',
}

class ModernButton(tk.Button):
    """Modern styled button"""
    def __init__(self, parent, **kwargs):
        super().__init__(parent, **kwargs)
        self.configure(
            relief='flat',
            borderwidth=0,
            font=('Segoe UI', 10),
            cursor='hand2'
        )
        self.bind('<Enter>', self.on_enter)
        self.bind('<Leave>', self.on_leave)
    
    def on_enter(self, e):
        self.configure(relief='raised', borderwidth=1)
    
    def on_leave(self, e):
        self.configure(relief='flat', borderwidth=0)

class SystemMonitor:
    """Monitor system resources"""
    def __init__(self):
        self.cpu_usage = []
        self.memory_usage = []
        self.gpu_usage = []
        self.timestamps = []
        self.start_time = time.time()
    
    def get_metrics(self):
        """Get current system metrics"""
        cpu = psutil.cpu_percent()
        memory = psutil.virtual_memory().percent
        
        current_time = time.time() - self.start_time
        self.timestamps.append(current_time)
        self.cpu_usage.append(cpu)
        self.memory_usage.append(memory)
        
        # Keep only last 100 points
        if len(self.timestamps) > 100:
            self.timestamps = self.timestamps[-100:]
            self.cpu_usage = self.cpu_usage[-100:]
            self.memory_usage = self.memory_usage[-100:]
        
        return {
            'cpu': cpu,
            'memory': memory,
            'timestamp': current_time
        }

class EnhancedTrainGUI:
    def __init__(self, root):
        self.root = root
        self.root.title('EthicalGPT Enhanced Trainer')
        self.root.geometry('1200x800')
        self.root.configure(bg='#f0f0f0')
        
        # Variables
        self.entries = {}
        self.checkboxes = {}
        self.progress_var = tk.DoubleVar()
        self.progress_bar = None
        self.summary_label = None
        self.total_steps = 0
        self.last_step = 0
        self.best_loss = None
        self.eta = None
        self.proc = None
        self.pause_button = None
        self.resume_button = None
        self.system_monitor = SystemMonitor()
        self.metrics_queue = queue.Queue()
        
        # Create interface
        self.create_interface()
        self.start_monitoring()
    
    def create_interface(self):
        """Create the main interface"""
        # Main container
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Create notebook for tabs
        notebook = ttk.Notebook(main_frame)
        notebook.pack(fill='both', expand=True)
        
        # Training tab
        training_frame = ttk.Frame(notebook)
        notebook.add(training_frame, text='Training Configuration')
        self.create_training_tab(training_frame)
        
        # Monitoring tab
        monitoring_frame = ttk.Frame(notebook)
        notebook.add(monitoring_frame, text='System Monitoring')
        self.create_monitoring_tab(monitoring_frame)
        
        # Logs tab
        logs_frame = ttk.Frame(notebook)
        notebook.add(logs_frame, text='Training Logs')
        self.create_logs_tab(logs_frame)
    
    def create_training_tab(self, parent):
        """Create training configuration tab"""
        # Left panel - Configuration
        config_frame = ttk.LabelFrame(parent, text='Training Configuration', padding=10)
        config_frame.pack(side='left', fill='y', padx=(0, 5))
        
        # Basic parameters
        basic_frame = ttk.LabelFrame(config_frame, text='Basic Parameters', padding=5)
        basic_frame.pack(fill='x', pady=(0, 10))
        
        basic_params = [
            ('Training File', 'train_file', 'file'),
            ('Training Glob (e.g. shards/dataset-*.txt)', 'train_glob', 'text'),
            ('Training Directory (recursive .txt)', 'train_dir', 'dir'),
            ('Output Directory', 'output_dir', 'dir'),
            ('Epochs', 'epochs', 'int'),
            ('Batch Size', 'batch_size', 'int'),
            ('Block Size', 'block_size', 'int'),
            ('Validation Split', 'val_split', 'float'),
            ('Random Seed', 'seed', 'int'),
        ]
        
        for label, key, param_type in basic_params:
            self.create_parameter_row(basic_frame, label, key, param_type)
        
        # Advanced parameters
        advanced_frame = ttk.LabelFrame(config_frame, text='Advanced Parameters', padding=5)
        advanced_frame.pack(fill='x', pady=(0, 10))
        
        advanced_params = [
            ('Learning Rate', 'learning_rate', 'float'),
            ('Gradient Accumulation Steps', 'gradient_accumulation_steps', 'int'),
            ('Warmup Steps', 'warmup_steps', 'int'),
            ('Weight Decay', 'weight_decay', 'float'),
            ('Max Gradient Norm', 'max_grad_norm', 'float'),
            ('Max Steps (prevents infinite training)', 'max_steps', 'int'),
            ('Num Workers (0=single worker, safer)', 'num_workers', 'int'),
            ('Grouping Stride', 'grouping_stride', 'int'),
            ('Max Memory Usage (0=unlimited)', 'max_memory_usage', 'text'),
        ]
        
        for label, key, param_type in advanced_params:
            self.create_parameter_row(advanced_frame, label, key, param_type)
        
        # Multi-source parameters
        ms_frame = ttk.LabelFrame(config_frame, text='Multi-Source Configuration', padding=5)
        ms_frame.pack(fill='x', pady=(0, 10))
        
        ms_params_dirs = [
            ('Wikipedia Directory', 'wikipedia_dir', 'dir'),
            ('Code Examples Directory', 'code_dir', 'dir'),
            ('Gutenberg Directory', 'gutenberg_dir', 'dir'),
        ]
        for label, key, param_type in ms_params_dirs:
            self.create_parameter_row(ms_frame, label, key, param_type)
        
        ms_params_weights = [
            ('Wikipedia Weight', 'wikipedia_weight', 'float'),
            ('Code Weight', 'code_weight', 'float'),
            ('Gutenberg Weight', 'gutenberg_weight', 'float'),
        ]
        for label, key, param_type in ms_params_weights:
            self.create_parameter_row(ms_frame, label, key, param_type)

        # Remote GPU integration
        remote_frame = ttk.LabelFrame(config_frame, text='Remote GPU (Optional)', padding=5)
        remote_frame.pack(fill='x', pady=(0, 10))
        self.create_parameter_row(remote_frame, 'Remote API Key', 'remote_api_key', 'text')
        self.create_parameter_row(remote_frame, 'Remote Endpoint/Job ID', 'remote_endpoint', 'text')
        # SSH/VM options (Lambda Cloud)
        self.create_parameter_row(remote_frame, 'SSH Host (ip or host)', 'ssh_host', 'text')
        self.create_parameter_row(remote_frame, 'SSH User', 'ssh_user', 'text')
        self.create_parameter_row(remote_frame, 'SSH Key Path (.pem)', 'ssh_key_path', 'text')
        self.create_parameter_row(remote_frame, 'Remote Project Dir', 'remote_project_dir', 'text')
        self.create_parameter_row(remote_frame, 'Remote Python Bin', 'remote_python', 'text')
        
        # Autosave parameters
        autosave_frame = ttk.LabelFrame(config_frame, text='Autosave Settings', padding=5)
        autosave_frame.pack(fill='x', pady=(0, 10))
        
        autosave_params = [
            ('Save Steps', 'save_steps', 'int'),
            ('Backup Interval', 'backup_interval', 'int'),
            ('Evaluation Steps', 'eval_steps', 'int'),
            ('Logging Steps', 'logging_steps', 'int'),
            ('Progress Save Interval', 'progress_save_interval', 'int'),
            ('Tokenization Batch Size', 'tokenization_batch_size', 'int'),
        ]
        
        for label, key, param_type in autosave_params:
            self.create_parameter_row(autosave_frame, label, key, param_type)
        
        # Options
        options_frame = ttk.LabelFrame(config_frame, text='Options', padding=5)
        options_frame.pack(fill='x', pady=(0, 10))
        
        # Resume checkbox
        resume_var = tk.BooleanVar()
        resume_check = ttk.Checkbutton(options_frame, text='Resume from checkpoint', variable=resume_var)
        resume_check.pack(anchor='w')
        self.checkboxes['resume'] = resume_var
        
        # Performance options
        perf_frame = ttk.LabelFrame(options_frame, text='Performance Optimizations', padding=5)
        perf_frame.pack(fill='x', pady=(10, 0))
        
        # Set anti-hang optimizations as defaults
        self.checkboxes['fp16'] = tk.BooleanVar(value=True)
        self.checkboxes['gradient_checkpointing'] = tk.BooleanVar(value=True)
        self.checkboxes['group_by_length'] = tk.BooleanVar()
        self.checkboxes['use_wandb'] = tk.BooleanVar()
        self.checkboxes['multi_source'] = tk.BooleanVar()
        self.checkboxes['streaming'] = tk.BooleanVar()  # Deliberately False by default
        self.checkboxes['disable_cache'] = tk.BooleanVar(value=True)
        self.checkboxes['log_throughput'] = tk.BooleanVar()
        
        ttk.Checkbutton(perf_frame, text='FP16 Training', variable=self.checkboxes['fp16']).pack(anchor='w')
        ttk.Checkbutton(perf_frame, text='Gradient Checkpointing', variable=self.checkboxes['gradient_checkpointing']).pack(anchor='w')
        ttk.Checkbutton(perf_frame, text='Group by Length', variable=self.checkboxes['group_by_length']).pack(anchor='w')
        ttk.Checkbutton(perf_frame, text='Use Weights & Biases', variable=self.checkboxes['use_wandb']).pack(anchor='w')
        ttk.Checkbutton(perf_frame, text='Multi-Source Training', variable=self.checkboxes['multi_source']).pack(anchor='w')
        streaming_frame = ttk.Frame(perf_frame)
        streaming_frame.pack(fill='x', anchor='w')
        ttk.Checkbutton(streaming_frame, text='Streaming (⚠️  WARNING: Can cause hanging!)', 
                       variable=self.checkboxes['streaming']).pack(side='left')
        
        # Add streaming warning callback
        self.checkboxes['streaming'].trace('w', self.on_streaming_change)
        ttk.Checkbutton(perf_frame, text='Disable Cache (save memory)', variable=self.checkboxes['disable_cache']).pack(anchor='w')
        ttk.Checkbutton(perf_frame, text='Log Throughput (tokens/sec)', variable=self.checkboxes['log_throughput']).pack(anchor='w')
        
        # Preset configurations
        preset_frame = ttk.LabelFrame(config_frame, text='Quick Configurations', padding=5)
        preset_frame.pack(fill='x', pady=(0, 10))
        
        preset_buttons_frame = ttk.Frame(preset_frame)
        preset_buttons_frame.pack(fill='x')
        
        ModernButton(preset_buttons_frame, text='Anti-Hang Config', 
                    command=self.apply_anti_hang_config, bg='#FF5722', fg='white').pack(side='left', fill='x', expand=True, padx=(0, 2))
        ModernButton(preset_buttons_frame, text='Quick Test', 
                    command=self.apply_quick_test_config, bg='#2196F3', fg='white').pack(side='left', fill='x', expand=True, padx=2)
        ModernButton(preset_buttons_frame, text='Production', 
                    command=self.apply_production_config, bg='#4CAF50', fg='white').pack(side='left', fill='x', expand=True, padx=(2, 0))
        
        # Control buttons
        control_frame = ttk.Frame(config_frame)
        control_frame.pack(fill='x', pady=10)
        
        self.start_btn = ModernButton(control_frame, text='Start Training', 
                                    command=self.start_training, bg='#4CAF50', fg='white')
        self.start_btn.pack(fill='x', pady=2)
        
        self.stop_btn = ModernButton(control_frame, text='Stop Training',
                                   command=self.stop_training, bg='#f44336', fg='white', state='disabled')
        self.stop_btn.pack(fill='x', pady=2)
        
        # Pause/Resume buttons
        pause_frame = ttk.Frame(control_frame)
        pause_frame.pack(fill='x', pady=5)
        
        self.pause_button = ModernButton(pause_frame, text="Pause", command=self.pause_training, bg='#FF9800', fg='white')
        self.pause_button.pack(side='left', fill='x', expand=True, padx=(0, 2))
        
        self.resume_button = ModernButton(pause_frame, text="Resume", command=self.resume_training, bg='#2196F3', fg='white', state='disabled')
        self.resume_button.pack(side='right', fill='x', expand=True, padx=(2, 0))
        
        # Status
        self.status_label = ttk.Label(config_frame, text='Ready to train', foreground='green')
        self.status_label.pack(pady=5)
        
        # Right panel - Progress and Summary
        progress_frame = ttk.Frame(parent)
        progress_frame.pack(side='right', fill='both', expand=True, padx=(5, 0))
        
        # Progress summary
        summary_frame = ttk.LabelFrame(progress_frame, text='Training Progress', padding=10)
        summary_frame.pack(fill='x', pady=(0, 10))
        
        self.summary_label = ttk.Label(summary_frame, text='Progress: Not started', font=('Consolas', 10))
        self.summary_label.pack(anchor='w')
        
        self.progress_bar = ttk.Progressbar(summary_frame, orient='horizontal', mode='determinate', 
                                          variable=self.progress_var, maximum=100)
        self.progress_bar.pack(fill='x', pady=5)
        
        # Quick stats
        stats_frame = ttk.LabelFrame(progress_frame, text='Quick Statistics', padding=10)
        stats_frame.pack(fill='x', pady=(0, 10))
        
        self.stats_labels = {}
        for stat in ['Current Step', 'Total Steps', 'Current Loss', 'Best Loss', 'ETA']:
            label = ttk.Label(stats_frame, text=f'{stat}: --')
            label.pack(anchor='w')
            self.stats_labels[stat] = label
    
    def create_monitoring_tab(self, parent):
        """Create system monitoring tab"""
        # System metrics
        metrics_frame = ttk.LabelFrame(parent, text='System Metrics', padding=10)
        metrics_frame.pack(fill='x', pady=(0, 10))
        
        self.metrics_labels = {}
        for metric in ['CPU Usage', 'Memory Usage', 'GPU Usage', 'Disk Usage']:
            frame = ttk.Frame(metrics_frame)
            frame.pack(fill='x', pady=2)
            
            label = ttk.Label(frame, text=f'{metric}:')
            label.pack(side='left')
            
            value_label = ttk.Label(frame, text='--')
            value_label.pack(side='right')
            
            self.metrics_labels[metric] = value_label
        
        # Charts
        charts_frame = ttk.LabelFrame(parent, text='Resource Usage Charts', padding=10)
        charts_frame.pack(fill='both', expand=True)
        
        # Create matplotlib figure
        self.fig, (self.ax1, self.ax2) = plt.subplots(2, 1, figsize=(8, 6))
        self.canvas = FigureCanvasTkAgg(self.fig, charts_frame)
        self.canvas.get_tk_widget().pack(fill='both', expand=True)
        
        # Initialize charts
        self.ax1.set_title('CPU and Memory Usage')
        self.ax1.set_ylabel('Usage (%)')
        self.ax1.grid(True)
        
        self.ax2.set_title('Training Progress')
        self.ax2.set_ylabel('Loss')
        self.ax2.set_xlabel('Step')
        self.ax2.grid(True)
        
        self.canvas.draw()
    
    def create_logs_tab(self, parent):
        """Create logs tab"""
        # Log controls
        control_frame = ttk.Frame(parent)
        control_frame.pack(fill='x', pady=(0, 5))
        
        ModernButton(control_frame, text='Clear Log', command=self.clear_log).pack(side='left', padx=(0, 5))
        ModernButton(control_frame, text='Save Log', command=self.save_log).pack(side='left', padx=(0, 5))
        ModernButton(control_frame, text='Export Metrics', command=self.export_metrics).pack(side='left')
        
        # Log area
        self.log = scrolledtext.ScrolledText(parent, width=80, height=30, state='disabled',
                                           bg='#1e1e1e', fg='#ffffff', font=('Consolas', 9))
        self.log.pack(fill='both', expand=True)
    
    def create_parameter_row(self, parent, label, key, param_type):
        """Create a parameter input row"""
        frame = ttk.Frame(parent)
        frame.pack(fill='x', pady=2)
        
        ttk.Label(frame, text=f'{label}:').pack(side='left')
        
        entry = ttk.Entry(frame, width=40)
        entry.pack(side='left', padx=(5, 5))
        entry.insert(0, str(DEFAULTS[key]))
        self.entries[key] = entry
        
        if param_type == 'file':
            ModernButton(frame, text='Browse', command=lambda: self.browse_file(key)).pack(side='right')
        elif param_type == 'dir':
            ModernButton(frame, text='Browse', command=lambda: self.browse_dir(key)).pack(side='right')
        # param_type 'text' is free text (e.g., for max_memory_usage)
    
    def browse_file(self, key):
        """Browse for file"""
        fname = filedialog.askopenfilename(filetypes=[('Text files', '*.txt'), ('All files', '*.*')])
        if fname:
            self.entries[key].delete(0, tk.END)
            self.entries[key].insert(0, fname)
    
    def browse_dir(self, key):
        """Browse for directory"""
        dname = filedialog.askdirectory()
        if dname:
            self.entries[key].delete(0, tk.END)
            self.entries[key].insert(0, dname)
    
    def start_monitoring(self):
        """Start system monitoring"""
        def monitor():
            while True:
                try:
                    metrics = self.system_monitor.get_metrics()
                    self.metrics_queue.put(('system', metrics))
                    time.sleep(2)
                except:
                    break
        
        threading.Thread(target=monitor, daemon=True).start()
        self.root.after(100, self.update_metrics)
    
    def update_metrics(self):
        """Update metrics display"""
        try:
            while not self.metrics_queue.empty():
                metric_type, data = self.metrics_queue.get_nowait()
                
                if metric_type == 'system':
                    self.metrics_labels['CPU Usage'].config(text=f"{data['cpu']:.1f}%")
                    self.metrics_labels['Memory Usage'].config(text=f"{data['memory']:.1f}%")
                    
                    # Update charts
                    if len(self.system_monitor.timestamps) > 1:
                        self.ax1.clear()
                        self.ax1.plot(self.system_monitor.timestamps, self.system_monitor.cpu_usage, label='CPU')
                        self.ax1.plot(self.system_monitor.timestamps, self.system_monitor.memory_usage, label='Memory')
                        self.ax1.set_title('System Resource Usage')
                        self.ax1.set_ylabel('Usage (%)')
                        self.ax1.legend()
                        self.ax1.grid(True)
                        self.canvas.draw()
        
        except queue.Empty:
            pass
        
        self.root.after(100, self.update_metrics)
    
    def validate_inputs(self):
        """Validate all inputs"""
        errors = []
        
        for key, entry in self.entries.items():
            val = entry.get().strip()
            
            if key in ['epochs', 'batch_size', 'block_size', 'seed', 'save_steps', 'backup_interval', 
                      'gradient_accumulation_steps', 'eval_steps', 'logging_steps', 'tokenization_batch_size',
                      'warmup_steps', 'num_workers', 'grouping_stride', 'max_steps']:
                try:
                    int_val = int(val)
                    if int_val < 0:
                        errors.append(f'{key} must be >= 0')
                except ValueError:
                    if val != '' or key not in ['train_glob']:
                        errors.append(f'{key} must be an integer')
            
            elif key in ['val_split', 'learning_rate', 'warmup_ratio', 'weight_decay', 'max_grad_norm',
                         'wikipedia_weight', 'code_weight', 'gutenberg_weight']:
                try:
                    float_val = float(val)
                    if float_val < 0:
                        errors.append(f'{key} must be non-negative')
                except ValueError:
                    errors.append(f'{key} must be a number')
            
            elif key in ['train_file', 'output_dir']:
                # allow empty if train_glob or train_dir or multi_source is used
                if not val and not self.checkboxes.get('multi_source', tk.BooleanVar(value=False)).get():
                    if not self.entries['train_glob'].get().strip() and not self.entries['train_dir'].get().strip():
                        errors.append(f"Provide --train_file or --train_glob or --train_dir (or enable Multi-Source)")
        
        if self.checkboxes.get('multi_source', tk.BooleanVar(value=False)).get():
            for dkey in ['wikipedia_dir', 'code_dir', 'gutenberg_dir']:
                dval = self.entries[dkey].get().strip()
                if not dval:
                    errors.append(f'{dkey} cannot be empty for multi-source')
        
        if errors:
            messagebox.showerror('Validation Error', '\n'.join(errors))
            return False
        
        return True
    
    def start_training(self):
        """Start training process"""
        if not self.validate_inputs():
            return
        
        # Remove any existing pause flags to prevent accidental pausing
        output_dir = self.entries['output_dir'].get()
        if output_dir:
            pause_flag_path = os.path.join(output_dir, "pause.flag")
            if os.path.exists(pause_flag_path):
                os.remove(pause_flag_path)
                self.append_log("Removed existing pause flag to prevent accidental pausing\n")
        
        # Build command
        args = {}
        for key, entry in self.entries.items():
            val = entry.get().strip()
            if key in ['epochs', 'batch_size', 'block_size', 'seed', 'save_steps', 'backup_interval', 
                      'gradient_accumulation_steps', 'eval_steps', 'logging_steps', 'tokenization_batch_size',
                      'warmup_steps', 'max_steps']:
                args[key] = int(val)
            elif key in ['val_split', 'learning_rate', 'warmup_ratio', 'weight_decay', 'max_grad_norm']:
                args[key] = float(val)
            else:
                args[key] = val
        
        # Add flags
        for key, var in self.checkboxes.items():
            if var.get():
                args[key] = True
        
        # Update UI
        self.start_btn.config(state='disabled')
        self.stop_btn.config(state='normal')
        self.status_label.config(text='Training in progress...', foreground='orange')
        
        # Clear log
        self.clear_log()
        
        # Start training thread
        threading.Thread(target=self.run_training, args=(args,), daemon=True).start()
    
    def run_training(self, args):
        """Run training process"""
        script_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'train_gpt2.py')

        # If SSH host is provided, run remotely
        ssh_host = self.entries.get('ssh_host').get().strip() if 'ssh_host' in self.entries else ''
        ssh_user = self.entries.get('ssh_user').get().strip() if 'ssh_user' in self.entries else 'ubuntu'
        ssh_key = self.entries.get('ssh_key_path').get().strip() if 'ssh_key_path' in self.entries else ''
        remote_dir = self.entries.get('remote_project_dir').get().strip() if 'remote_project_dir' in self.entries else '~/ethicalgpt'
        remote_python = self.entries.get('remote_python').get().strip() if 'remote_python' in self.entries else 'python'

        is_remote = bool(ssh_host)

        if not is_remote:
            cmd = ['python', script_path]
        else:
            # Build remote command
            remote_script = os.path.join(remote_dir, 'ethicalgpt-data', 'train_gpt2.py')
            cmd = ['ssh', '-i', ssh_key, f'{ssh_user}@{ssh_host}', f'cd {remote_dir} && {remote_python} {remote_script}']
        
        # Add arguments
        for key, value in args.items():
            if isinstance(value, bool) and value:
                if is_remote:
                    cmd[-1] += f' --{key}'
                else:
                    cmd.append(f'--{key}')
            elif not isinstance(value, bool) and str(value) != '':
                if is_remote:
                    # Quote value safely
                    v = str(value).replace('"', '\\"')
                    cmd[-1] += f' --{key} "{v}"'
                else:
                    cmd.append(f'--{key}')
                    cmd.append(str(value))
        
        # If multi_source is checked, remove --train_file/glob/dir if blank to avoid confusion
        if self.checkboxes.get('multi_source', tk.BooleanVar(value=False)).get():
            cleaned = []
            skip_next = False
            for i, tok in enumerate(cmd):
                if skip_next:
                    skip_next = False
                    continue
                if tok in ['--train_file', '--train_glob', '--train_dir']:
                    if i+1 < len(cmd) and (cmd[i+1] == '' or cmd[i+1].lower() == 'none'):
                        skip_next = True
                        continue
                cleaned.append(tok)
            cmd = cleaned
        
        self.append_log('Command: ' + ' '.join(cmd) + '\n\n')
        self.append_log('=== Enhanced EthicalGPT Training Started ===\n')
        
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  bufsize=1, universal_newlines=True)
            self.proc = proc
            
            if proc.stdout:
                for line in proc.stdout:
                    self.parse_and_update_progress(line)
                    self.append_log(line)
            
            proc.wait()
            
            if proc.returncode == 0:
                self.append_log('\n=== Training Completed Successfully! ===\n')
                self.status_label.config(text='Training completed successfully', foreground='green')
            else:
                self.append_log(f'\n=== Training Failed (exit code {proc.returncode}) ===\n')
                self.status_label.config(text='Training failed', foreground='red')
        
        except Exception as e:
            self.append_log(f'\n=== Error: {e} ===\n')
            self.status_label.config(text='Training error occurred', foreground='red')
        
        finally:
            self.proc = None
            self.start_btn.config(state='normal')
            self.stop_btn.config(state='disabled')
    
    def stop_training(self):
        """Stop training process"""
        if self.proc:
            self.append_log('\nStopping training...\n')
            self.proc.terminate()
            self.status_label.config(text='Stopping training...', foreground='red')
    
    def pause_training(self):
        """Pause training"""
        output_dir = self.entries['output_dir'].get()
        if output_dir:
            # Add confirmation dialog
            if not messagebox.askyesno("Confirm Pause", "Are you sure you want to pause training?"):
                return
                
            flag_path = os.path.join(output_dir, "pause.flag")
            with open(flag_path, "w") as f:
                f.write("pause")
            self.pause_button.config(state='disabled')
            self.resume_button.config(state='normal')
            self.append_log("Training pause requested. Waiting for next checkpoint...\n")
    
    def resume_training(self):
        """Resume training"""
        output_dir = self.entries['output_dir'].get()
        if output_dir:
            flag_path = os.path.join(output_dir, "pause.flag")
            if os.path.exists(flag_path):
                os.remove(flag_path)
                self.append_log("Training resume requested. Resuming...\n")
            self.pause_button.config(state='normal')
            self.resume_button.config(state='disabled')
    
    def parse_and_update_progress(self, line):
        """Parse training output and update progress"""
        # Parse step information
        step_match = re.search(r"Step (\d+)/(\d+)", line)
        if step_match:
            step = int(step_match.group(1))
            total = int(step_match.group(2))
            self.last_step = step
            self.total_steps = total
            percent = (step / total) * 100 if total > 0 else 0
            self.progress_var.set(percent)
        
        # Parse loss
        loss_match = re.search(r"loss: ([0-9.]+)", line, re.IGNORECASE)
        if loss_match:
            loss = float(loss_match.group(1))
            if self.best_loss is None or loss < self.best_loss:
                self.best_loss = loss
        
        # Parse ETA
        eta_match = re.search(r"ETA: ([0-9:]+)", line)
        if eta_match:
            self.eta = eta_match.group(1)
        
        # Update summary
        self.update_summary()
    
    def update_summary(self):
        """Update summary display"""
        summary = f"Step: {self.last_step}/{self.total_steps}"
        if self.best_loss is not None:
            summary += f" | Best Loss: {self.best_loss:.4f}"
        if self.eta:
            summary += f" | ETA: {self.eta}"
        
        self.summary_label.config(text=summary)
        
        # Update stats
        self.stats_labels['Current Step'].config(text=f"Current Step: {self.last_step}")
        self.stats_labels['Total Steps'].config(text=f"Total Steps: {self.total_steps}")
        if self.best_loss is not None:
            self.stats_labels['Best Loss'].config(text=f"Best Loss: {self.best_loss:.4f}")
        if self.eta:
            self.stats_labels['ETA'].config(text=f"ETA: {self.eta}")
    
    def clear_log(self):
        """Clear log area"""
        self.log.config(state='normal')
        self.log.delete(1.0, tk.END)
        self.log.config(state='disabled')
    
    def save_log(self):
        """Save log to file"""
        fname = filedialog.asksaveasfilename(defaultextension='.txt', 
                                           filetypes=[('Text files', '*.txt'), ('All files', '*.*')])
        if fname:
            try:
                with open(fname, 'w', encoding='utf-8') as f:
                    f.write(self.log.get(1.0, tk.END))
                messagebox.showinfo('Success', f'Log saved to {fname}')
            except Exception as e:
                messagebox.showerror('Error', f'Failed to save log: {e}')
    
    def export_metrics(self):
        """Export metrics to JSON"""
        fname = filedialog.asksaveasfilename(defaultextension='.json', 
                                           filetypes=[('JSON files', '*.json')])
        if fname:
            try:
                metrics = {
                    'timestamp': datetime.now().isoformat(),
                    'system_metrics': {
                        'cpu_usage': self.system_monitor.cpu_usage,
                        'memory_usage': self.system_monitor.memory_usage,
                        'timestamps': self.system_monitor.timestamps
                    },
                    'training_metrics': {
                        'current_step': self.last_step,
                        'total_steps': self.total_steps,
                        'best_loss': self.best_loss,
                        'eta': self.eta
                    }
                }
                
                with open(fname, 'w') as f:
                    json.dump(metrics, f, indent=2)
                
                messagebox.showinfo('Success', f'Metrics exported to {fname}')
            except Exception as e:
                messagebox.showerror('Error', f'Failed to export metrics: {e}')
    
    def append_log(self, text):
        """Append text to log"""
        self.log.config(state='normal')
        self.log.insert(tk.END, text)
        self.log.see(tk.END)
        self.log.config(state='disabled')
    
    def on_streaming_change(self, *args):
        """Warn user when streaming is enabled"""
        if self.checkboxes['streaming'].get():
            result = messagebox.askyesno(
                "Streaming Warning",
                "⚠️  WARNING: Streaming mode can cause training to hang indefinitely with large datasets!\n\n"
                "This happened with your 5.4GB dataset and required force-killing the process.\n\n"
                "Recommended: Use 'Anti-Hang Config' instead.\n\n"
                "Continue with streaming anyway?",
                icon='warning'
            )
            if not result:
                self.checkboxes['streaming'].set(False)
    
    def apply_anti_hang_config(self):
        """Apply anti-hanging configuration"""
        if messagebox.askyesno("Apply Anti-Hang Config", 
                              "This will apply settings optimized to prevent training from hanging.\n"
                              "Based on the solution that fixed your 5-hour hang issue.\n\nApply?"):
            
            # Core anti-hang settings
            self.entries['batch_size'].delete(0, tk.END)
            self.entries['batch_size'].insert(0, '8')
            
            self.entries['gradient_accumulation_steps'].delete(0, tk.END)
            self.entries['gradient_accumulation_steps'].insert(0, '16')
            
            self.entries['block_size'].delete(0, tk.END)
            self.entries['block_size'].insert(0, '512')
            
            self.entries['tokenization_batch_size'].delete(0, tk.END)
            self.entries['tokenization_batch_size'].insert(0, '1000')
            
            self.entries['num_workers'].delete(0, tk.END)
            self.entries['num_workers'].insert(0, '0')
            
            self.entries['max_steps'].delete(0, tk.END)
            self.entries['max_steps'].insert(0, '10000')
            
            self.entries['val_split'].delete(0, tk.END)
            self.entries['val_split'].insert(0, '0.005')
            
            # Checkboxes
            self.checkboxes['streaming'].set(False)  # CRITICAL: Disable streaming
            self.checkboxes['disable_cache'].set(True)
            self.checkboxes['fp16'].set(True)
            self.checkboxes['gradient_checkpointing'].set(True)
            
            messagebox.showinfo("Config Applied", 
                               "✅ Anti-hang configuration applied!\n\n"
                               "Key changes:\n"
                               "• Disabled streaming (main cause of hanging)\n"
                               "• Set workers=0 (Windows compatibility)\n"
                               "• Optimized batch sizes and memory settings\n"
                               "• Added max_steps limit")
    
    def apply_quick_test_config(self):
        """Apply quick test configuration (50 steps)"""
        if messagebox.askyesno("Apply Quick Test Config", 
                              "This will configure training for a quick 50-step test.\n"
                              "Perfect for validating that training works.\n\nApply?"):
            
            # Apply anti-hang base first
            self.apply_anti_hang_config()
            
            # Override with quick test settings
            self.entries['batch_size'].delete(0, tk.END)
            self.entries['batch_size'].insert(0, '4')
            
            self.entries['gradient_accumulation_steps'].delete(0, tk.END)
            self.entries['gradient_accumulation_steps'].insert(0, '8')
            
            self.entries['block_size'].delete(0, tk.END)
            self.entries['block_size'].insert(0, '256')
            
            self.entries['max_steps'].delete(0, tk.END)
            self.entries['max_steps'].insert(0, '50')
            
            self.entries['save_steps'].delete(0, tk.END)
            self.entries['save_steps'].insert(0, '25')
            
            self.entries['logging_steps'].delete(0, tk.END)
            self.entries['logging_steps'].insert(0, '10')
            
            self.entries['output_dir'].delete(0, tk.END)
            self.entries['output_dir'].insert(0, './quick_test')
            
            messagebox.showinfo("Config Applied", 
                               "✅ Quick test configuration applied!\n\n"
                               "This will run 50 training steps to verify everything works.")
    
    def apply_production_config(self):
        """Apply production configuration"""
        if messagebox.askyesno("Apply Production Config", 
                              "This will apply settings optimized for full production training.\n"
                              "Includes anti-hang protections.\n\nApply?"):
            
            # Apply anti-hang base first
            self.apply_anti_hang_config()
            
            # Override with production settings
            self.entries['max_steps'].delete(0, tk.END)
            self.entries['max_steps'].insert(0, '50000')
            
            self.entries['save_steps'].delete(0, tk.END)
            self.entries['save_steps'].insert(0, '1000')
            
            self.entries['logging_steps'].delete(0, tk.END)
            self.entries['logging_steps'].insert(0, '100')
            
            self.entries['warmup_steps'].delete(0, tk.END)
            self.entries['warmup_steps'].insert(0, '1000')
            
            # Enable throughput logging for production
            self.checkboxes['log_throughput'].set(True)
            
            messagebox.showinfo("Config Applied", 
                               "✅ Production configuration applied!\n\n"
                               "This will run a full 50,000-step training with anti-hang protections.")

def main():
    root = tk.Tk()
    app = EnhancedTrainGUI(root)
    root.mainloop()

if __name__ == '__main__':
    main() 