
import os
import shutil
import librosa
import numpy as np
import soundfile as sf

# --------------------------------------------------
# INPUT FILES
# --------------------------------------------------

full_path = r"D:\DataSet\test_audio\0009fFIM1eYThaPg.mp3"
vocal_path = "test_vocals.wav"

# --------------------------------------------------
# OUTPUT DIRECTORIES
# --------------------------------------------------

output_base = "cvsm_preprocessed"

full_dir = os.path.join(output_base, "full")
vocal_dir = os.path.join(output_base, "vocals")
accomp_dir = os.path.join(output_base, "accomp")

# Remove old output to avoid stale segments
if os.path.exists(output_base):
    shutil.rmtree(output_base)

for folder in [full_dir, vocal_dir, accomp_dir]:
    os.makedirs(folder, exist_ok=True)

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

SAMPLE_RATE = 16000
NUM_SEGMENTS = 6
SEGMENT_LENGTH = 80000
TARGET_LENGTH = NUM_SEGMENTS * SEGMENT_LENGTH

# --------------------------------------------------
# LOAD AUDIO
# --------------------------------------------------

print("Loading full audio and vocals...")

song_full, _ = librosa.load(
    full_path,
    sr=SAMPLE_RATE,
    mono=True
)

song_vocal, _ = librosa.load(
    vocal_path,
    sr=SAMPLE_RATE,
    mono=True
)

print("Full audio length:", len(song_full))
print("Vocal audio length:", len(song_vocal))

# --------------------------------------------------
# PAD OR TRUNCATE TO 30 SECONDS
# --------------------------------------------------

song_full = song_full[:TARGET_LENGTH]
song_vocal = song_vocal[:TARGET_LENGTH]

if len(song_full) < TARGET_LENGTH:
    song_full = np.pad(
        song_full,
        (0, TARGET_LENGTH - len(song_full))
    )

if len(song_vocal) < TARGET_LENGTH:
    song_vocal = np.pad(
        song_vocal,
        (0, TARGET_LENGTH - len(song_vocal))
    )

# --------------------------------------------------
# CREATE SIX 5-SECOND SEGMENTS
# --------------------------------------------------

full_segments = song_full.reshape(
    NUM_SEGMENTS,
    SEGMENT_LENGTH
)

vocal_segments = song_vocal.reshape(
    NUM_SEGMENTS,
    SEGMENT_LENGTH
)

print("\nProcessing six segments...")

# --------------------------------------------------
# PROCESS EACH SEGMENT
# --------------------------------------------------

for i in range(NUM_SEGMENTS):

    full = full_segments[i].copy()
    vocal = vocal_segments[i].copy()

    # Friend's vocal threshold
    if np.mean(np.abs(vocal)) <= 0.01:
        vocal[:] = 0

    # Calculate accompaniment
    accomp = full - vocal

    # Normalize full audio
    if np.mean(np.abs(full)) > 0:

        full = full / (
            np.linalg.norm(full) + 1e-9
        )

        sf.write(
            os.path.join(full_dir, f"segment_{i}.wav"),
            full,
            SAMPLE_RATE
        )

    # Normalize vocals
    if np.mean(np.abs(vocal)) > 0:

        vocal = vocal / (
            np.linalg.norm(vocal) + 1e-9
        )

        sf.write(
            os.path.join(vocal_dir, f"segment_{i}.wav"),
            vocal,
            SAMPLE_RATE
        )

    # Normalize accompaniment
    if np.mean(np.abs(accomp)) > 0:

        accomp = accomp / (
            np.linalg.norm(accomp) + 1e-9
        )

        sf.write(
            os.path.join(accomp_dir, f"segment_{i}.wav"),
            accomp,
            SAMPLE_RATE
        )

    print(
        f"Segment {i}: "
        f"Full={np.mean(np.abs(full_segments[i])):.6f}, "
        f"Vocal={np.mean(np.abs(vocal_segments[i])):.6f}"
    )

# --------------------------------------------------
# FINAL REPORT
# --------------------------------------------------

print("\n========== PREPROCESSING RESULTS ==========")

print("Full segments:",
      len(os.listdir(full_dir)))

print("Vocal segments:",
      len(os.listdir(vocal_dir)))

print("Accompaniment segments:",
      len(os.listdir(accomp_dir)))

print("\nPREPROCESSING COMPLETED.")
