
import io
import sys
from pathlib import Path

import librosa
import numpy as np
import torch
import torch.nn.functional as F

from openunmix import predict


# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = PROJECT_ROOT / "pytorch_backend"

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from efficientnet_cvsm import CVSMEfficientNetB0


# ==========================================
# 2. CONFIGURATION
# ==========================================

SAMPLE_RATE = 16000
TOTAL_DURATION = 30

SEGMENT_DURATION = 5
WINDOW_DURATION = 1

SAMPLES_PER_SEGMENT = SAMPLE_RATE * SEGMENT_DURATION
SAMPLES_PER_WINDOW = SAMPLE_RATE * WINDOW_DURATION

NUM_SEGMENTS = TOTAL_DURATION // SEGMENT_DURATION
NUM_WINDOWS = SEGMENT_DURATION // WINDOW_DURATION

MAX_FILE_SIZE = 50 * 1024 * 1024

DEVICE = torch.device("cpu")

torch.set_num_threads(4)


# ==========================================
# 3. AUDIO VALIDATION AND DECODING
# ==========================================

def validate_audio(uploaded_file):

    raw = uploaded_file.getvalue()

    if not raw:
        raise ValueError("The uploaded audio file is empty.")

    if len(raw) > MAX_FILE_SIZE:
        raise ValueError("File size exceeds the 50 MB limit.")

    extension = uploaded_file.name.lower().rsplit(".", 1)

    if len(extension) != 2 or extension[1] not in {
        "mp3", "wav", "flac"
    }:
        raise ValueError("Upload an MP3, WAV or FLAC file.")

    try:
        audio, sr = librosa.load(
            io.BytesIO(raw),
            sr=None,
            mono=False
        )

    except Exception as exc:
        raise ValueError(
            f"Could not decode {uploaded_file.name}."
        ) from exc

    if audio.size == 0:
        raise ValueError("The audio contains no samples.")

    # Convert mono input to stereo.
    if audio.ndim == 1:
        audio = np.stack([audio, audio], axis=0)

    elif audio.ndim == 2:

        if audio.shape[0] > 2:
            audio = audio[:2]

    else:
        raise ValueError(
            f"Unexpected audio shape: {audio.shape}"
        )

    duration = audio.shape[1] / sr

    if duration < TOTAL_DURATION:
        raise ValueError(
            f"{uploaded_file.name} is {duration:.2f} seconds long. "
            "Each song must be at least 30 seconds."
        )

    # Use the first 30 seconds.
    audio = audio[:, :int(TOTAL_DURATION * sr)]

    if not np.isfinite(audio).all():
        raise ValueError("Audio contains invalid values.")

    if np.mean(np.abs(audio)) < 1e-4:
        raise ValueError("The uploaded audio is silent or too quiet.")

    return audio.astype(np.float32), sr


# ==========================================
# 4. CVSM PYTORCH BACKEND
# ==========================================

class CVSMBackend:

    def __init__(self):

        self.device = DEVICE

        self.encoder = self._load_encoder()

        # Load original TensorFlow Mel filter bank.
        mel_path = BACKEND_DIR / "cvsm_mel_weights.npy"

        if not mel_path.exists():
            raise FileNotFoundError(
                f"Mel filter bank not found: {mel_path}"
            )

        mel_weights = np.load(mel_path)

        if mel_weights.shape != (513, 64):
            raise ValueError(
                f"Unexpected Mel filter shape: {mel_weights.shape}"
            )

        self.mel_weights = torch.from_numpy(
            mel_weights.astype(np.float32)
        ).to(self.device)

        # TensorFlow-compatible periodic Hann window.
        self.window = torch.hann_window(
            400,
            periodic=True,
            dtype=torch.float32,
            device=self.device
        )

        print("----------------------------------")
        print("CVSM PyTorch backend initialized.")
        print("Device:", self.device)
        print("Checkpoint: checkpoint-40")
        print("Embedding dimension: 1280")
        print("Vocal separator: Open-Unmix")
        print("Audio duration: 30 seconds")
        print("Segments: 6")
        print("Windows per segment: 5")
        print("----------------------------------")


    # ======================================
    # LOAD CHECKPOINT-40
    # ======================================

    def _load_encoder(self):

        model_path = BACKEND_DIR / "cvsm_pytorch_encoder_40.pth"

        if not model_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {model_path}"
            )

        model = CVSMEfficientNetB0()

        checkpoint = torch.load(
            model_path,
            map_location=self.device,
            weights_only=True
        )

        model.load_state_dict(checkpoint, strict=True)

        model.to(self.device)
        model.eval()

        return model


    # ======================================
    # OPEN-UNMIX VOCAL EXTRACTION
    # ======================================

    def _extract_vocals(self, audio, sr):

        audio_tensor = torch.from_numpy(
            audio
        ).float()

        print("Starting Open-Unmix vocal extraction...")

        with torch.inference_mode():

            estimates = predict.separate(
                audio_tensor,
                rate=sr,
                model_str_or_path="umx",
                targets=["vocals"],
                niter=0,
                device="cpu"
            )

        # Open-Unmix returns a dictionary.
        if not isinstance(estimates, dict):
            raise TypeError(
                "Unexpected Open-Unmix output: "
                f"{type(estimates)}"
            )

        if "vocals" not in estimates:
            raise KeyError(
                "Vocals not found in Open-Unmix output. "
                f"Available keys: {list(estimates.keys())}"
            )

        vocals = estimates["vocals"]

        if not isinstance(vocals, torch.Tensor):
            raise TypeError(
                f"Unexpected vocal output type: {type(vocals)}"
            )

        vocals = vocals.cpu().numpy()

        # Remove batch dimension.
        if vocals.ndim == 3:

            if vocals.shape[0] != 1:
                raise ValueError(
                    f"Unexpected vocal batch shape: {vocals.shape}"
                )

            vocals = vocals[0]

        # Convert stereo to mono.
        if vocals.ndim == 2:

            vocal_mono = np.mean(
                vocals,
                axis=0
            )

        elif vocals.ndim == 1:

            vocal_mono = vocals

        else:
            raise ValueError(
                f"Unexpected vocal shape: {vocals.shape}"
            )

        if not np.isfinite(vocal_mono).all():
            raise ValueError(
                "Open-Unmix produced invalid vocal audio."
            )

        print("Open-Unmix extraction successful.")
        print("Extracted vocal shape:", vocal_mono.shape)

        return vocal_mono.astype(np.float32)


    # ======================================
    # RESAMPLE AND PREPROCESS AUDIO
    # ======================================

    def _preprocess_audio(self, full_audio, vocals, sr):

        print("Starting audio preprocessing...")

        # Convert original stereo song to mono.
        full_mono = np.mean(
            full_audio,
            axis=0
        )

        # Resample original audio to 16 kHz.
        full_16k = librosa.resample(
            full_mono,
            orig_sr=sr,
            target_sr=SAMPLE_RATE
        )

        # Resample extracted vocals to 16 kHz.
        vocals_16k = librosa.resample(
            vocals,
            orig_sr=sr,
            target_sr=SAMPLE_RATE
        )

        required_samples = TOTAL_DURATION * SAMPLE_RATE

        # Pad or truncate to exactly 30 seconds.
        full_16k = self._fix_length(
            full_16k,
            required_samples
        )

        vocals_16k = self._fix_length(
            vocals_16k,
            required_samples
        )

        # Split into six 5-second segments.
        full_segments = full_16k.reshape(
            NUM_SEGMENTS,
            SAMPLES_PER_SEGMENT
        )

        vocal_segments = vocals_16k.reshape(
            NUM_SEGMENTS,
            SAMPLES_PER_SEGMENT
        )

        processed_segments = []

        for i in range(NUM_SEGMENTS):

            full_segment = full_segments[i].copy()
            vocal_segment = vocal_segments[i].copy()

            # Suppress low-energy vocal segments.
            if np.mean(np.abs(vocal_segment)) <= 0.01:
                vocal_segment[:] = 0.0

            # Calculate accompaniment.
            accompaniment = full_segment - vocal_segment

            # L2 normalize vocal segment.
            if np.mean(np.abs(vocal_segment)) > 0:

                norm = np.linalg.norm(vocal_segment)

                if norm > 0:
                    vocal_segment = (
                        vocal_segment / (norm + 1e-9)
                    )

            processed_segments.append(
                vocal_segment.astype(np.float32)
            )

            print(
                f"Segment {i + 1}: "
                f"Mean amplitude = "
                f"{np.mean(np.abs(vocal_segment)):.6f}"
            )

        processed_segments = np.asarray(
            processed_segments,
            dtype=np.float32
        )

        print("Preprocessing completed.")
        print("Vocal segments:", processed_segments.shape)

        return processed_segments


    # ======================================
    # FIX AUDIO LENGTH
    # ======================================

    @staticmethod
    def _fix_length(audio, required_samples):

        if len(audio) < required_samples:

            audio = np.pad(
                audio,
                (0, required_samples - len(audio))
            )

        else:

            audio = audio[:required_samples]

        return audio.astype(np.float32)


    # ======================================
    # COMPUTE CVSM LOG-MEL FEATURES
    # ======================================

    def _compute_log_mel(self, chunks):

        waveform = torch.from_numpy(
            chunks
        ).to(self.device)

        # Create 400-sample frames with 160-sample hop.
        frames = waveform.unfold(
            dimension=1,
            size=400,
            step=160
        )

        if frames.shape[1] != 98:
            raise ValueError(
                f"Unexpected STFT frame count: {frames.shape}"
            )

        # Apply periodic Hann window.
        frames = frames * self.window

        # Pad each frame to FFT length 1024.
        frames = F.pad(
            frames,
            (0, 1024 - 400)
        )

        # Real FFT.
        spectrum = torch.fft.rfft(
            frames,
            n=1024,
            dim=-1
        )

        magnitude = torch.abs(spectrum)

        # Apply original 64-band Mel filter bank.
        mel_spec = torch.matmul(
            magnitude,
            self.mel_weights
        )

        # Original CVSM clipping.
        mel_spec = torch.clamp(
            mel_spec,
            min=1e-5,
            max=1e8
        )

        # Natural logarithm.
        log_mel = torch.log(mel_spec)

        # Shape: (batch, 98, 64, 1)
        return log_mel.unsqueeze(-1)


    # ======================================
    # EXTRACT ONE-SECOND WINDOW EMBEDDINGS
    # ======================================

    def _extract_window_embeddings(self, segment):

        windows = []

        # Split each 5-second segment into five 1-second windows.
        for i in range(NUM_WINDOWS):

            start = i * SAMPLES_PER_WINDOW
            end = start + SAMPLES_PER_WINDOW

            window = segment[start:end]

            # Skip silent windows.
            if np.mean(np.abs(window)) < 1e-7:
                continue

            windows.append(window)

        if not windows:
            return None

        windows = np.asarray(
            windows,
            dtype=np.float32
        )

        # Compute Log-Mel features.
        features = self._compute_log_mel(windows)

        # Encoder input: (batch, 1, 98, 64)
        with torch.inference_mode():

            embeddings = self.encoder(
                features.permute(0, 3, 1, 2)
            )

        embeddings = embeddings.cpu().numpy()

        if embeddings.shape != (len(windows), 1280):
            raise ValueError(
                f"Unexpected embedding shape: {embeddings.shape}"
            )

        if not np.isfinite(embeddings).all():
            raise ValueError(
                "Encoder generated invalid embeddings."
            )

        # Average all usable window embeddings.
        mean_embedding = embeddings.mean(axis=0)

        # L2 normalize segment embedding.
        norm = np.linalg.norm(mean_embedding)

        if norm == 0 or not np.isfinite(norm):
            return None

        normalized_embedding = mean_embedding / norm

        return normalized_embedding.astype(np.float32)


    # ======================================
    # GENERATE SONG EMBEDDING
    # ======================================

    def _song_embedding(self, uploaded_file):

        print("\nProcessing:", uploaded_file.name)

        # Step 1: Decode and validate audio.
        full_audio, sr = validate_audio(uploaded_file)

        print("Original sample rate:", sr)
        print("Original audio shape:", full_audio.shape)

        # Step 2: Extract vocals.
        vocals = self._extract_vocals(
            full_audio,
            sr
        )

        # Step 3: Preprocess into six 5-second segments.
        vocal_segments = self._preprocess_audio(
            full_audio,
            vocals,
            sr
        )

        # Step 4: Generate one embedding per segment.
        segment_embeddings = []

        for i, segment in enumerate(vocal_segments):

            print(
                f"Generating embedding for segment {i + 1}..."
            )

            embedding = self._extract_window_embeddings(
                segment
            )

            if embedding is not None:

                segment_embeddings.append(embedding)

                print(
                    f"Segment {i + 1} embedding generated."
                )

            else:

                print(
                    f"Segment {i + 1} skipped: no usable vocals."
                )

        if not segment_embeddings:
            raise ValueError(
                "No usable vocal embeddings could be generated."
            )

        # Step 5: Average all segment embeddings.
        song_embedding = np.mean(
            segment_embeddings,
            axis=0
        )

        # Step 6: Normalize final song embedding.
        norm = np.linalg.norm(song_embedding)

        if norm == 0 or not np.isfinite(norm):
            raise ValueError(
                "Invalid final song embedding."
            )

        song_embedding = song_embedding / norm

        print(
            f"{uploaded_file.name}: "
            f"{len(segment_embeddings)} segment embeddings generated."
        )

        print(
            "Final song embedding shape:",
            song_embedding.shape
        )

        print(
            "Final embedding norm:",
            np.linalg.norm(song_embedding)
        )

        return song_embedding.astype(np.float32)


    # ======================================
    # COMPARE TWO SONGS
    # ======================================

    def compare(self, file_a, name_a, file_b, name_b):

        print("\n========== SONG A ==========")

        embedding_a = self._song_embedding(file_a)

        print("\n========== SONG B ==========")

        embedding_b = self._song_embedding(file_b)

        # Cosine similarity.
        similarity = float(
            np.dot(embedding_a, embedding_b)
        )

        similarity = float(
            np.clip(similarity, -1.0, 1.0)
        )

        print("\n========== FINAL RESULT ==========")
        print("Song A:", name_a)
        print("Song B:", name_b)
        print("Cosine similarity:", similarity)
        print("==================================")

        return similarity
