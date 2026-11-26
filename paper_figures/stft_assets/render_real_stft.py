from pathlib import Path

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np


AUDIO = Path(
    "/datasets/voxceleb2_exchange_datasets/nvme_cache_luseel/"
    "hard2/hard2_test/mixture/mixture_00000.wav"
)
OUTPUT = Path(__file__).resolve().parent
SAMPLE_RATE = 16_000
CLIP_SECONDS = 2.56
N_FFT = 2_048
HOP_LENGTH = 512


def main() -> None:
    waveform, sr = librosa.load(AUDIO, sr=SAMPLE_RATE, mono=False)
    if waveform.ndim == 1:
        waveform = np.stack([waveform, waveform], axis=0)

    clip_samples = int(CLIP_SECONDS * sr)
    start = max(0, (waveform.shape[-1] - clip_samples) // 2)
    waveform = waveform[:, start : start + clip_samples]

    spectra = [
        librosa.stft(
            ear,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            win_length=N_FFT,
            window="hann",
            center=True,
        )
        for ear in waveform
    ]
    magnitudes = [np.abs(spectrum) for spectrum in spectra]
    mean_magnitude = np.mean(magnitudes, axis=0)
    magnitude_db = librosa.amplitude_to_db(mean_magnitude, ref=np.max, top_db=80.0)

    # Borderless asset for insertion into the architecture figure.
    fig, ax = plt.subplots(figsize=(6.4, 2.5), dpi=300)
    ax.imshow(
        magnitude_db,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        cmap="magma",
        extent=(0.0, CLIP_SECONDS, 0.0, sr / 2.0),
    )
    ax.set_axis_off()
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    fig.savefig(OUTPUT / "hard2_real_mixture_stft_clean.png", bbox_inches="tight", pad_inches=0)
    plt.close(fig)

    # Labeled version for checking that the asset is a real STFT.
    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=240)
    image = librosa.display.specshow(
        magnitude_db,
        sr=sr,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        x_axis="time",
        y_axis="hz",
        cmap="magma",
        ax=ax,
    )
    ax.set(title="Hard2 binaural mixture STFT (L/R mean magnitude)", xlabel="Time (s)", ylabel="Frequency (Hz)")
    colorbar = fig.colorbar(image, ax=ax, format="%+2.0f dB", pad=0.02)
    colorbar.set_label("Magnitude relative to peak")
    fig.tight_layout()
    fig.savefig(OUTPUT / "hard2_real_mixture_stft_labeled.png", bbox_inches="tight")
    plt.close(fig)

    reconstructed = np.stack(
        [
            librosa.istft(
                spectrum,
                hop_length=HOP_LENGTH,
                win_length=N_FFT,
                window="hann",
                center=True,
                length=clip_samples,
            )
            for spectrum in spectra
        ],
        axis=0,
    )
    time = np.arange(clip_samples) / sr
    peak = max(float(np.abs(reconstructed).max()), 1e-6)

    # Transparent, borderless stereo waveform for the iSTFT output icon.
    fig, ax = plt.subplots(figsize=(6.4, 2.0), dpi=300)
    ax.plot(time, reconstructed[0], color="#5B3FD6", linewidth=0.65, alpha=0.90)
    ax.plot(time, reconstructed[1], color="#EF7F35", linewidth=0.65, alpha=0.75)
    ax.set_xlim(0.0, CLIP_SECONDS)
    ax.set_ylim(-peak * 1.04, peak * 1.04)
    ax.set_axis_off()
    fig.patch.set_alpha(0.0)
    ax.patch.set_alpha(0.0)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    fig.savefig(
        OUTPUT / "hard2_real_istft_waveform_clean.png",
        transparent=True,
        bbox_inches="tight",
        pad_inches=0,
    )
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 3.2), dpi=240)
    ax.plot(time, reconstructed[0], color="#5B3FD6", linewidth=0.75, label="Left")
    ax.plot(time, reconstructed[1], color="#EF7F35", linewidth=0.75, alpha=0.80, label="Right")
    ax.set(title="iSTFT reconstruction of the same binaural mixture", xlabel="Time (s)", ylabel="Amplitude")
    ax.set_xlim(0.0, CLIP_SECONDS)
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(OUTPUT / "hard2_real_istft_waveform_labeled.png", bbox_inches="tight")
    plt.close(fig)

    print(f"audio={AUDIO}")
    print(f"segment_start_s={start / sr:.3f}")
    print(f"shape={magnitude_db.shape}, min_db={magnitude_db.min():.1f}, max_db={magnitude_db.max():.1f}")
    print(f"istft_max_abs_error={np.max(np.abs(reconstructed - waveform)):.3e}")


if __name__ == "__main__":
    main()
