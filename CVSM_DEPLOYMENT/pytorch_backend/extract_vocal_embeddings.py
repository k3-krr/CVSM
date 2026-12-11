
import os
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from efficientnet_cvsm import CVSMEfficientNetB0

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DEVICE = torch.device("cpu")

torch.set_num_threads(4)

VOCAL_DIR = "cvsm_preprocessed/vocals"

WEIGHTS_PATH = "cvsm_pytorch_encoder_40.pth"
MEL_PATH = "cvsm_mel_weights.npy"

OUTPUT_PATH = "cvsm_vocal_embeddings_40.npy"

SAMPLE_RATE = 16000
WINDOW_LENGTH = 16000

# --------------------------------------------------
# LOAD MEL MATRIX
# --------------------------------------------------

print("Loading Mel weights...")

mel_matrix = np.load(MEL_PATH)

mel_matrix = torch.from_numpy(
    mel_matrix
).float()

print("Mel matrix shape:", mel_matrix.shape)

# --------------------------------------------------
# LOAD CHECKPOINT-40 MODEL
# --------------------------------------------------

print("\nLoading checkpoint-40 PyTorch encoder...")

model = CVSMEfficientNetB0().to(DEVICE)

state_dict = torch.load(
    WEIGHTS_PATH,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(state_dict, strict=True)

model.eval()

print("Checkpoint-40 loaded successfully.")

# --------------------------------------------------
# AUDIO TO MEL FEATURES
# --------------------------------------------------

def extract_features(audio):

    waveform = torch.from_numpy(
        audio.astype(np.float32)
    ).unsqueeze(0)

    # TensorFlow-compatible STFT framing
    frames = waveform.unfold(
        1,
        400,
        160
    )

    window = torch.hann_window(
        400,
        periodic=True
    )

    frames = frames * window

    frames = F.pad(
        frames,
        (0, 1024 - 400)
    )

    stft = torch.fft.rfft(
        frames,
        n=1024,
        dim=-1
    )

    magnitude = torch.abs(stft)

    # Apply the saved TensorFlow Mel matrix
    mel = torch.matmul(
        magnitude,
        mel_matrix
    )

    mel = torch.clamp(
        mel,
        min=1e-5,
        max=1e8
    )

    features = torch.log(mel)

    # Shape: (1, 1, 98, 64)
    features = features.unsqueeze(1)

    return features

# --------------------------------------------------
# LOAD MODEL INPUT SEGMENTS
# --------------------------------------------------

files = sorted([
    f for f in os.listdir(VOCAL_DIR)
    if f.lower().endswith(".wav")
])

print("\nVocal segments found:", len(files))

if len(files) == 0:
    raise RuntimeError("No vocal segments found.")

all_embeddings = []

# --------------------------------------------------
# PROCESS EACH 5-SECOND SEGMENT
# --------------------------------------------------

for filename in files:

    print("\nProcessing:", filename)

    path = os.path.join(
        VOCAL_DIR,
        filename
    )

    audio, sr = sf.read(path)

    if sr != SAMPLE_RATE:
        raise ValueError(
            f"Expected 16000 Hz, got {sr}"
        )

    if audio.ndim != 1:
        raise ValueError(
            "Expected mono audio."
        )

    if len(audio) != 80000:
        raise ValueError(
            f"Expected 80000 samples, got {len(audio)}"
        )

    window_embeddings = []

    # Five 1-second windows
    for i in range(5):

        start = i * WINDOW_LENGTH
        end = start + WINDOW_LENGTH

        window_audio = audio[start:end]

        # Match friend's low-energy window check
        if np.mean(np.abs(window_audio)) < 1e-7:
            continue

        features = extract_features(
            window_audio
        )

        if features.shape != (1, 1, 98, 64):
            raise ValueError(
                f"Unexpected feature shape: {features.shape}"
            )

        with torch.inference_mode():

            embedding = model(
                features.to(DEVICE)
            )

        embedding = embedding.cpu().numpy()[0]

        if embedding.shape != (1280,):
            raise ValueError(
                f"Unexpected embedding shape: {embedding.shape}"
            )

        window_embeddings.append(embedding)

        print(
            f"Window {i}: embedding shape = {embedding.shape}"
        )

    if len(window_embeddings) == 0:
        raise RuntimeError(
            f"No valid windows in {filename}"
        )

    # Average five window embeddings
    segment_embedding = np.mean(
        window_embeddings,
        axis=0
    )

    # L2 normalize final segment embedding
    norm = np.linalg.norm(segment_embedding)

    if norm == 0:
        raise ValueError("Zero-norm embedding.")

    segment_embedding = (
        segment_embedding / norm
    )

    all_embeddings.append(segment_embedding)

    print(
        "Segment embedding:",
        segment_embedding.shape
    )

# --------------------------------------------------
# SAVE ALL EMBEDDINGS
# --------------------------------------------------

all_embeddings = np.asarray(
    all_embeddings,
    dtype=np.float32
)

np.save(
    OUTPUT_PATH,
    all_embeddings
)

print("\n========== EMBEDDING RESULTS ==========")

print("Embedding matrix shape:", all_embeddings.shape)

print("Saved:", OUTPUT_PATH)

print(
    "Embedding norms:",
    np.linalg.norm(all_embeddings, axis=1)
)

print("\nVOCAL EMBEDDING EXTRACTION COMPLETED.")
