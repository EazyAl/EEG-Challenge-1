# %% [markdown]
# <a target="_blank" href="https://colab.research.google.com/github/eeg2025/startkit/blob/main/challenge_1.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>

# %% [markdown]
# # Challenge 1: Cross-Task Transfer Learning!
#
# ## How can we use the knowledge from one EEG Decoding task into another?
#
# Transfer learning is a widespread technique used in deep learning. It uses knowledge learned from one source task/domain in another target task/domain. It has been studied in depth in computer vision, natural language processing, and speech, but what about EEG brain decoding?
#
# The cross-task transfer learning scenario in EEG decoding is remarkably underexplored in comparison to the developers of new models, [Aristimunha et al., (2023)](https://arxiv.org/abs/2308.02408), even though it can be much more useful for real applications, see [Wimpff et al. (2025)](https://arxiv.org/abs/2502.06828), [Wu et al. (2025)](https://arxiv.org/abs/2507.09882).
#
# Our Challenge 1 addresses a key goal in neurotechnology: decoding cognitive function from EEG using the pre-trained knowledge from another. In other words, developing models that can effectively transfer/adapt/adjust/fine-tune knowledge from passive EEG tasks to active tasks.
#
# The ability to generalize and transfer is something critical that we believe should be focused. To go beyond just comparing metrics numbers that are often not comparable, given the specificities of EEG, such as pre-processing, inter-subject variability, and many other unique components of this type of data.
#
# This means your submitted model might be trained on a subset of tasks and fine-tuned on data from another condition, evaluating its capacity to generalize with task-specific fine-tuning.

# %% [markdown]
# __________
#
# Note: For simplicity purposes, we will only show how to do the decoding directly in our target task, and it is up to the teams to think about how to use the passive task to perform the pre-training.

# %% [markdown]
# ---
# ## Summary table for this start kit
#
# In this tutorial, we are going to show in more detail what we want from Challenge 1:
#
# **Contents**:
#
# 0. Understand the Contrast Change Detection - CCD task.
# 1. Understand the [`EEGChallengeDataset`](https://eeglab.org/EEGDash/api/eegdash.html#eegdash.EEGChallengeDataset) object.
# 2. Preparing the dataloaders.
# 3. Building the deep learning model with [`braindecode`](https://braindecode.org/stable/models/models_table.html).
# 4. Designing the training loop.
# 5. Training the model.
# 6. Evaluating test performance.
# 7. Going further, *benchmark go brrr!*

# %% Install dependencies on colab [code] tags=["hide-input"]
# !pip install braindecode
# !pip install eegdash

# %% Imports and setup [code]
from pathlib import Path
import torch
import numpy as np
from braindecode.datasets import BaseConcatDataset
from braindecode.preprocessing import preprocess, Preprocessor, create_windows_from_events
from braindecode.models import EEGNeX
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.utils import check_random_state
from typing import Optional
from torch.nn import Module
from torch.optim.lr_scheduler import LRScheduler
from tqdm import tqdm
import copy
from joblib import Parallel, delayed

# %% Test Mode Configuration [code]
# Set to True for minimal testing (checks preprocessing/data loading without full training)
TEST_MODE = True  # Set to False for full training

if TEST_MODE:
    print("=" * 60)
    print("RUNNING IN TEST MODE - Minimal compute for validation")
    print("=" * 60)
    MAX_SUBJECTS = 1  # Use only 1 subject for testing
    MAX_WINDOWS = 50  # Limit windows to 50 for testing
    TEST_EPOCHS = 1  # Only 1 epoch for testing
else:
    MAX_SUBJECTS = None  # Use all subjects
    MAX_WINDOWS = None  # Use all windows
    TEST_EPOCHS = None  # Use full epoch count

# Identify whether a CUDA-enabled GPU is available
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    msg = 'CUDA-enabled GPU found. Training should be faster.'
else:
    msg = (
        "No GPU found. Training will be carried out on CPU, which might be "
        "slower.\n\nIf running on Google Colab, you can request a GPU runtime by"
        " clicking\n`Runtime/Change runtime type` in the top bar menu, then "
        "selecting 'T4 GPU'\nunder 'Hardware accelerator'."
    )
print(msg)

# %% [markdown]
# ## 1. What are we decoding?
#
# The Contrast Change Detection (CCD) task relates to [Steady-State Visual Evoked Potentials (SSVEP)](https://en.wikipedia.org/wiki/Steady-state_visually_evoked_potential) and [Event-Related Potentials (ERP)](https://en.wikipedia.org/wiki/Event-related_potential).
#
# Algorithmically, what the subject sees during recording is:
#
# * Two flickering striped discs: one tilted left, one tilted right.
# * After a variable delay, **one disc's contrast gradually increases** **while the other decreases**.
# * They **press left or right** to indicate which disc got stronger.
# * They receive **feedback** (🙂 correct / 🙁 incorrect).
#
# **The task parallels SSVEP and ERP:**
#
# * The continuous flicker **tags the EEG at fixed frequencies (and harmonics)** → SSVEP-like signals.
# * The **ramp onset**, the **button press**, and the **feedback** are **time-locked events** that yield ERP-like components.
#
# Your task (**label**) is to predict the response time for the subject during this windows.

# %% Load the data [code]
from pathlib import Path
from eegdash.dataset import EEGChallengeDataset
from eegdash.hbn.windows import (
    annotate_trials_with_target,
    add_aux_anchors,
    add_extras_columns,
    keep_only_recordings_with,
)
DATA_DIR = Path("data")
DATA_DIR.mkdir(parents=True, exist_ok=True)

dataset_ccd = EEGChallengeDataset(
    task="contrastChangeDetection",
    release="R5", 
    cache_dir=DATA_DIR,
    mini=True
)

# For visualization purposes, we will see just one object.
raw = dataset_ccd.datasets[0].raw  # get the Raw object of the first recording

# To download all data directly, you can do:
# raws = Parallel(n_jobs=-1)(
#     delayed(lambda d: d.raw)(d) for d in dataset_ccd.datasets
# )

# %% Create windows of interest [code]
EPOCH_LEN_S = 2.0
SFREQ = 100  # by definition here

# Define z-score normalization function for braindecode preprocessing
def z_score_normalize(data):
    """
    Z-score normalization (standardization) per channel.
    Makes each channel have zero mean and unit variance.
    
    Parameters:
    -----------
    data : array-like
        EEG data (n_channels, n_times) or similar shape
        
    Returns:
    --------
    normalized_data : array-like
        Z-score normalized data
    """
    # Calculate mean and std along the time axis (last axis)
    # Keep dimensions for broadcasting
    data = np.array(data)
    mean = np.mean(data, axis=-1, keepdims=True)
    std = np.std(data, axis=-1, keepdims=True)
    # Avoid division by zero
    std = np.where(std < 1e-8, 1.0, std)
    # Normalize
    normalized = (data - mean) / std
    return normalized

transformation_offline = [
    # Trial annotation preprocessing
    Preprocessor(
        annotate_trials_with_target,
        target_field="rt_from_stimulus", epoch_length=EPOCH_LEN_S,
        require_stimulus=True, require_response=True,
        apply_on_array=False,
    ),
    Preprocessor(add_aux_anchors, apply_on_array=False),
    
    # Z-score normalization (standardization) per channel
    # This makes each channel have zero mean and unit variance
    Preprocessor(z_score_normalize, apply_on_array=True),
]
preprocess(dataset_ccd, transformation_offline, n_jobs=1)

ANCHOR = "stimulus_anchor"
SHIFT_AFTER_STIM = 0.5
WINDOW_LEN = 2.0

# Keep only recordings that actually contain stimulus anchors
dataset = keep_only_recordings_with(ANCHOR, dataset_ccd)

# Create single-interval windows (stim-locked, long enough to include the response)
single_windows = create_windows_from_events(
    dataset,
    mapping={ANCHOR: 0},
    trial_start_offset_samples=int(SHIFT_AFTER_STIM * SFREQ),                 # +0.5 s
    trial_stop_offset_samples=int((SHIFT_AFTER_STIM + WINDOW_LEN) * SFREQ),   # +2.5 s
    window_size_samples=int(EPOCH_LEN_S * SFREQ),
    window_stride_samples=SFREQ,
    preload=True,
)

# Injecting metadata into the extra mne annotation.
single_windows = add_extras_columns(
    single_windows,
    dataset,
    desc=ANCHOR,
    keys=("target", "rt_from_stimulus", "rt_from_trialstart",
          "stimulus_onset", "response_onset", "correct", "response_type")
)

# %% Artifact removal [code]
# Remove windows with extreme amplitudes (artifacts)
# Since data is z-score normalized, use standard deviation-based threshold
print(f"Windows before artifact removal: {len(single_windows)}")

def is_good_window(window_data, threshold_std=5.0):
    """
    Check if window has acceptable amplitude (no artifacts).
    
    Since data is z-score normalized, we use standard deviations as threshold.
    
    Parameters:
    -----------
    window_data : array-like
        EEG window data (n_channels, n_times)
    threshold_std : float
        Maximum allowed peak-to-peak amplitude in standard deviations
        
    Returns:
    --------
    bool : True if window passes artifact rejection
    """
    # Calculate peak-to-peak amplitude for each channel
    peak_to_peak = window_data.max(axis=-1) - window_data.min(axis=-1)
    # Keep windows where all channels have reasonable amplitude
    # For z-score normalized data, threshold is in standard deviations
    return (np.abs(peak_to_peak) < threshold_std).all()

# Filter windows based on amplitude threshold
n_windows_before = len(single_windows)
good_indices = []
for i in range(len(single_windows)):
    X, y = single_windows[i]
    # X is typically (n_channels, n_times)
    if is_good_window(X, threshold_std=5.0):  # 5 standard deviations
        good_indices.append(i)

if len(good_indices) < n_windows_before:
    # Filter the dataset to keep only good windows
    single_windows = single_windows[good_indices]
    n_removed = n_windows_before - len(single_windows)
    print(f"Windows after artifact removal: {len(single_windows)}")
    print(f"Removed {n_removed} artifact windows ({100*n_removed/n_windows_before:.1f}%)")
else:
    print("No artifacts detected, keeping all windows")

# %% Split the data [code]
# Extract meta information
meta_information = single_windows.get_metadata()

# Limit subjects in test mode
subjects = meta_information["subject"].unique()
sub_rm = ["NDARWV769JM7", "NDARME789TD2", "NDARUA442ZVF", "NDARJP304NK1",
          "NDARTY128YLU", "NDARDW550GU6", "NDARLD243KRE", "NDARUJ292JXV", "NDARBA381JGH"]
subjects = [s for s in subjects if s not in sub_rm]

# In test mode, limit to first few subjects
if TEST_MODE and MAX_SUBJECTS is not None:
    subjects = subjects[:MAX_SUBJECTS]
    print(f"TEST MODE: Limiting to {len(subjects)} subject(s): {subjects}")

# Inspect meta information (skip plot in test mode for speed)
if not TEST_MODE:
    from matplotlib.pylab import plt
    fig, ax = plt.subplots(figsize=(15, 5))
    ax = meta_information["target"].plot.hist(bins=30, ax=ax, color='lightblue')
    ax.set_xlabel("Response Time (s)")
    ax.set_ylabel("Frequency")
    ax.set_title("Distribution of Response Times")
    plt.savefig("response_time_distribution.png")

valid_frac = 0.1
test_frac = 0.1
seed = 2025

train_subj, valid_test_subject = train_test_split(
    subjects, test_size=(valid_frac + test_frac), random_state=check_random_state(seed), shuffle=True
)

valid_subj, test_subj = train_test_split(
    valid_test_subject, test_size=test_frac, random_state=check_random_state(seed + 1), shuffle=True
)

# Sanity check
assert (set(valid_subj) | set(test_subj) | set(train_subj)) == set(subjects)

# Create train/valid/test splits for the windows
subject_split = single_windows.split("subject")
train_set = []
valid_set = []
test_set = []

for s in subject_split:
    if s in train_subj:
        train_set.append(subject_split[s])
    elif s in valid_subj:
        valid_set.append(subject_split[s])
    elif s in test_subj:
        test_set.append(subject_split[s])

train_set = BaseConcatDataset(train_set)
valid_set = BaseConcatDataset(valid_set)
test_set = BaseConcatDataset(test_set)

# Limit windows in test mode (simplified - just limit batch size and don't process all data)
if TEST_MODE and MAX_WINDOWS is not None:
    print(f"TEST MODE: Will limit processing to first {MAX_WINDOWS} windows during training")
    # We'll handle this via DataLoader sampling or early stopping in training

print("Number of examples in each split in the minirelease")
print(f"Train:\t{len(train_set)}")
print(f"Valid:\t{len(valid_set)}")
print(f"Test:\t{len(test_set)}")

# %% Create dataloaders [code]
# Use smaller batch size in test mode for faster processing
batch_size = 4 if TEST_MODE else 128
num_workers = 0 # avoid multiprocessing issues on macOS, but you can set it to >0 on Linux, or wrapped this code into function.

train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers)
valid_loader = DataLoader(valid_set, batch_size=batch_size, shuffle=False, num_workers=num_workers)
test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers)

# %% Build the model [code]
# For any braindecode model, you can initialize only inputing the signal related parameters
# You can use any Pytorch module that you want here.
model = EEGNeX(
    n_chans=129,      # 129 channels
    n_outputs=1,      # 1 output for regression
    n_times=200,      # 2 seconds
    sfreq=100,        # sample frequency 100 Hz
)

print(model)
model.to(device)

# %% Validate Preprocessing and Data Loading [code]
# Test that preprocessing worked correctly
if TEST_MODE:
    print("\n" + "=" * 60)
    print("VALIDATING PREPROCESSING AND DATA LOADING")
    print("=" * 60)
    
    # Test a few windows from the dataset
    print("\n1. Testing window shapes and normalization:")
    for i in range(min(3, len(train_set))):
        X, y = train_set[i]
        print(f"   Window {i}: X shape={X.shape}, y={y.item():.4f}")
        # Check normalization (mean should be ~0, std should be ~1)
        mean_per_channel = np.mean(X.numpy(), axis=-1)
        std_per_channel = np.std(X.numpy(), axis=-1)
        print(f"      Channel means (first 5): {mean_per_channel[:5]}")
        print(f"      Channel stds (first 5): {std_per_channel[:5]}")
        # Verify normalization
        if np.abs(mean_per_channel).max() < 0.1 and 0.9 < std_per_channel.mean() < 1.1:
            print(f"      ✓ Normalization looks good!")
        else:
            print(f"      ⚠ Normalization may need adjustment")
    
    # Test dataloader
    print("\n2. Testing DataLoader:")
    test_loader = DataLoader(train_set, batch_size=4, shuffle=False, num_workers=0)
    for batch_idx, batch in enumerate(test_loader):
        X, y = batch[0], batch[1]
        print(f"   Batch {batch_idx}: X shape={X.shape}, y shape={y.shape}")
        if batch_idx >= 2:  # Only test first 3 batches
            break
    
    # Test forward pass
    print("\n3. Testing model forward pass:")
    model.eval()
    with torch.no_grad():
        test_X = torch.randn(2, 129, 200).to(device)  # Batch of 2, 129 chans, 200 timepoints
        test_output = model(test_X)
        print(f"   Input shape: {test_X.shape}")
        print(f"   Output shape: {test_output.shape}")
        print(f"   ✓ Model forward pass successful!")
    
    print("\n" + "=" * 60)
    print("PREPROCESSING AND DATA LOADING VALIDATION COMPLETE")
    print("=" * 60 + "\n")

# %% Define training functions [code]
def train_one_epoch(
    dataloader: DataLoader,
    model: Module,
    loss_fn,
    optimizer,
    scheduler: Optional[LRScheduler],
    epoch: int,
    device,
    print_batch_stats: bool = True,
    max_batches: Optional[int] = None,  # Limit batches in test mode
):
    model.train()

    total_loss = 0.0
    sum_sq_err = 0.0
    n_samples = 0
    
    # Limit total batches in test mode
    total_iterations = min(len(dataloader), max_batches) if max_batches else len(dataloader)

    progress_bar = tqdm(
        enumerate(dataloader), total=total_iterations, disable=not print_batch_stats
    )

    for batch_idx, batch in progress_bar:
        # Stop early in test mode
        if max_batches and batch_idx >= max_batches:
            break
        # Support datasets that may return (X, y) or (X, y, ...)
        X, y = batch[0], batch[1]
        X, y = X.to(device).float(), y.to(device).float()

        optimizer.zero_grad(set_to_none=True)
        preds = model(X)
        loss = loss_fn(preds, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        # Flatten to 1D for regression metrics and accumulate squared error
        preds_flat = preds.detach().view(-1)
        y_flat = y.detach().view(-1)
        sum_sq_err += torch.sum((preds_flat - y_flat) ** 2).item()
        n_samples += y_flat.numel()

        if print_batch_stats:
            running_rmse = (sum_sq_err / max(n_samples, 1)) ** 0.5
            progress_bar.set_description(
                f"Epoch {epoch}, Batch {batch_idx + 1}/{len(dataloader)}, "
                f"Loss: {loss.item():.6f}, RMSE: {running_rmse:.6f}"
            )

    if scheduler is not None:
        scheduler.step()

    avg_loss = total_loss / len(dataloader)
    rmse = (sum_sq_err / max(n_samples, 1)) ** 0.5
    return avg_loss, rmse

@torch.no_grad()
def valid_model(
    dataloader: DataLoader,
    model: Module,
    loss_fn,
    device,
    print_batch_stats: bool = True,
):
    model.eval()

    total_loss = 0.0
    sum_sq_err = 0.0
    n_batches = len(dataloader)
    n_samples = 0

    iterator = tqdm(
        enumerate(dataloader),
        total=n_batches,
        disable=not print_batch_stats
    )

    for batch_idx, batch in iterator:
        # Supports (X, y) or (X, y, ...)
        X, y = batch[0], batch[1]
        X, y = X.to(device).float(), y.to(device).float()

        preds = model(X)
        batch_loss = loss_fn(preds, y).item()
        total_loss += batch_loss

        preds_flat = preds.detach().view(-1)
        y_flat = y.detach().view(-1)
        sum_sq_err += torch.sum((preds_flat - y_flat) ** 2).item()
        n_samples += y_flat.numel()

        if print_batch_stats:
            running_rmse = (sum_sq_err / max(n_samples, 1)) ** 0.5
            iterator.set_description(
                f"Val Batch {batch_idx + 1}/{n_batches}, "
                f"Loss: {batch_loss:.6f}, RMSE: {running_rmse:.6f}"
            )

    avg_loss = total_loss / n_batches if n_batches else float("nan")
    rmse = (sum_sq_err / max(n_samples, 1)) ** 0.5

    print(f"Val RMSE: {rmse:.6f}, Val Loss: {avg_loss:.6f}\n")
    return avg_loss, rmse

# %% Train the model [code]
lr = 1E-3
weight_decay = 1E-5
n_epochs = TEST_EPOCHS if TEST_MODE else 100
early_stopping_patience = 50

if TEST_MODE:
    print(f"TEST MODE: Training for only {n_epochs} epoch(s) to validate training loop")

optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs - 1)
loss_fn = torch.nn.MSELoss()

patience = 5
min_delta = 1e-4
best_rmse = float("inf")
epochs_no_improve = 0
best_state, best_epoch = None, None

for epoch in range(1, n_epochs + 1):
    print(f"Epoch {epoch}/{n_epochs}: ", end="")

    # Limit batches in test mode for faster testing
    max_batches = 10 if TEST_MODE else None  # Only process 10 batches in test mode
    
    train_loss, train_rmse = train_one_epoch(
        train_loader, model, loss_fn, optimizer, scheduler, epoch, device,
        max_batches=max_batches
    )
    val_loss, val_rmse = valid_model(test_loader, model, loss_fn, device)

    print(
        f"Train RMSE: {train_rmse:.6f}, "
        f"Average Train Loss: {train_loss:.6f}, "
        f"Val RMSE: {val_rmse:.6f}, "
        f"Average Val Loss: {val_loss:.6f}"
    )

    if val_rmse < best_rmse - min_delta:
        best_rmse = val_rmse
        best_state = copy.deepcopy(model.state_dict())
        best_epoch = epoch
        epochs_no_improve = 0
    else:
        epochs_no_improve += 1
        if epochs_no_improve >= patience:
            print(f"Early stopping at epoch {epoch}. Best Val RMSE: {best_rmse:.6f} (epoch {best_epoch})")
            break

if best_state is not None:
    model.load_state_dict(best_state)

# %% Save the model [code]
if not TEST_MODE:
    torch.save(model.state_dict(), "weights_challenge_1.pt")
    print("Model saved as 'weights_challenge_1.pt'")
else:
    print("\nTEST MODE: Skipping model save. Set TEST_MODE=False to train and save the full model.")