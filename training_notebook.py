# /// script
# [tool.marimo.runtime]
# on_cell_change = "lazy"
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")

with app.setup:
    import hashlib
    import os
    import random
    import re
    import shutil
    import signal
    import subprocess
    import time
    from pathlib import Path
    from urllib.parse import urlparse
    from zipfile import ZipFile

    import marimo as mo
    import numpy as np
    import pooch
    import yaml
    from huggingface_hub import hf_hub_download


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Training a microWakeWord Model

    **The model generated will most likely not be usable for everyday use; it may be difficult to trigger or falsely activates too frequently. You will most likely have to experiment with many different settings to obtain a decent model!**

    At the end of this notebook, you will be able to download a tflite file. To use this in ESPHome, you need to write a model manifest JSON file. See the [ESPHome documentation](https://esphome.io/components/micro_wake_word) for the details and the [model repo](https://github.com/esphome/micro-wake-word-models/tree/main/models/v2) for examples.

    This notebook is set to `on_cell_change = "lazy"` (see the header of this file): changing a cell marks the cells after it as stale instead of re-running them, so editing a setting can't start a long download, generation or training run by itself. Run the cells you want, top to bottom.
    """)
    return


@app.cell
def _():
    # How the wake word is written for each voice model type. Each type has several variants
    # with different intonation, and the clips cycle through them, so the model doesn't only
    # hear one pitch contour. Piper takes espeak phonemes, where ↑ is a rising ending and
    # ↓ a falling one. Kokoro takes text, and its inflection comes from the punctuation.
    # Kokoro's frontend would guess "GLaDOS", so its pronunciation is spelled out in Kokoro's
    # own phoneme set (A = eɪ, O = oʊ).
    # target_word = 'okay_GLAD_ohss'
    target_words = {
        "piper": [
            "oʊˈkeɪ ɡlˈæ dˈoʊs↑",
            "oʊˈkeɪ ɡlˈæ dˈoʊs",
            "oʊˈkeɪ ɡlˈæ dˈoʊs↓",
            "oʊˈkeɪ, ɡlˈæ dˈoʊs.",
            "oʊˈkeɪ ɡlˈæ dˈoʊs?",
            "oʊˈkeɪ ɡlˈæ dˈoʊs!",
        ],
        "kokoro": [
            "okay [GLaDOS](/ɡlˈædˌOs/)",
            "okay [GLaDOS](/ɡlˈædˌOs/)?",
            "okay, [GLaDOS](/ɡlˈædˌOs/)!",
            "Okay [GLaDOS](/ɡlˈædˌOs/).",
            "okay, [GLaDOS](/ɡlˈædˌOs/)",
            "okay [GLaDOS](/ɡlˈædˌOs/)!",
        ],
    }
    piper_model_dir = "piper-models/"

    # The voice models that generate the wake word (and near-miss) clips, and how many wake
    # word clips each one makes. The augmented features take about 0.8 MB per clip, so the
    # sum of "samples" sets the disk space: to add a voice model without using more space,
    # take its clips from another model's "samples".
    # Different TTS engines keep the model from learning one engine's voice artifacts.
    # "name" is the model's folder under the samples folders (SAMPLES_DIR/<name>/), so it
    # must be unique. The same "type" can be used more than once, for example two Piper voices.
    voice_models = [
        {
            "name": "piper_libritts",
            "type": "piper",
            # PyTorch generator model (.pt). Unlike the .onnx voices, it generates in batches
            # on the GPU and blends speakers together for more voice variety.
            "model_url": "https://github.com/rhasspy/piper-sample-generator/releases/download/v2.0.0/en_US-libritts_r-medium.pt",
            "model_sha256": "e95ee53770bf598c354a6e6dbfc95ccb259aeeb501d35a86be8a767429ab0ff6",
            "metadata_url": "https://raw.githubusercontent.com/rhasspy/piper-sample-generator/v3.2.0/models/en_US-libritts_r-medium.pt.json",
            "metadata_sha256": "119118e510d0b8a7a0c8649a0668640d6db9b00239e874169d964853a8d15848",
            "samples": 80_000,
        },
        {
            # Kokoro-82M (StyleTTS2, a different architecture from Piper's VITS). Its model
            # and voices download from Hugging Face the first time it runs.
            "name": "kokoro",
            "type": "kokoro",
            "samples": 20_000,
        },
    ]
    SAMPLES_DIR = "data/generated_samples"
    # Piper settings. Each is a list and every batch of clips uses one combination of them,
    # cycling through all combinations. Narrow lists make every clip sound alike.
    #   LENGTH_SCALES: speed (lower is faster)
    #   NOISE_SCALES: overall variability, including pitch contour
    #   NOISE_SCALE_WS: variability in how long each phoneme lasts
    LENGTH_SCALES = [0.7, 0.8, 0.9]
    NOISE_SCALES = [0.5, 0.667, 0.9]
    NOISE_SCALE_WS = [0.2, 0.5, 0.8]

    assert len({m["name"] for m in voice_models}) == len(voice_models), (
        "voice model names must be unique"
    )

    # Inside a voice model's folder, Piper clips are named <n>.wav and Kokoro clips kokoro_<n>.wav.
    CLIP_PREFIXES = {"piper": "", "kokoro": "kokoro_"}

    # Where each Piper voice model and its metadata are saved.
    for _voice_model in voice_models:
        if _voice_model["type"] != "piper":
            continue
        _model_path = os.path.join(
            piper_model_dir, os.path.basename(urlparse(_voice_model["model_url"]).path)
        )
        _voice_model["model_path"] = _model_path
        _voice_model["metadata_path"] = _model_path + ".json"
    return (
        CLIP_PREFIXES,
        LENGTH_SCALES,
        NOISE_SCALES,
        NOISE_SCALE_WS,
        SAMPLES_DIR,
        piper_model_dir,
        target_words,
        voice_models,
    )


@app.cell
def _(
    CLIP_PREFIXES,
    LENGTH_SCALES,
    NOISE_SCALES,
    NOISE_SCALE_WS,
    voice_models,
):
    def run(command):
        """Run a command, showing its output in the cell as it comes. Raises if it fails.
        Interrupting the cell stops the command too."""
        # In its own process group, so an interrupt reaches the Python process behind `uv run`.
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        assert process.stdout is not None
        try:
            while chunk := process.stdout.read1(4096):
                print(chunk.decode(errors="replace"), end="", flush=True)
        except KeyboardInterrupt:
            os.killpg(process.pid, signal.SIGINT)
            process.wait()
            raise
        if process.wait() != 0:
            raise RuntimeError(
                f"{command[0]} failed with exit code {process.returncode}"
            )

    def extract_zip(zip_path, folder):
        """Extract a zip that holds a single top-level folder to `folder`, which must have
        that folder's name. It is extracted to <folder>.part and moved once complete, so an
        interrupted extraction is never mistaken for a complete one."""
        folder = Path(folder)
        staging_dir = Path(f"{folder}.part")
        shutil.rmtree(staging_dir, ignore_errors=True)
        run(["unzip", "-q", str(zip_path), "-d", str(staging_dir)])
        os.rename(staging_dir / folder.name, folder)
        shutil.rmtree(staging_dir)

    def generate_clips(voice_model, text, count, output_dir, phonemes=False):
        """Generate `count` clips with one voice model. `text` is a phrase, a list of phrases
        or a file with one phrase per line. The clips cycle through the phrases. `phonemes`
        tells Piper that `text` is phonemes. Each generator runs in its own uv environment
        because their dependencies conflict."""
        if count <= 0:
            return
        if isinstance(text, list):
            phrases_path = Path("data/phrases") / f"{voice_model['name']}.txt"
            phrases_path.parent.mkdir(parents=True, exist_ok=True)
            phrases_path.write_text("\n".join(text) + "\n", encoding="utf-8")
            text = str(phrases_path)
        if voice_model["type"] == "piper":
            # piper-sample-generator pins audiomentations==0.33.0, which conflicts with
            # microWakeWord's newer version.
            run(
                [
                    "uv",
                    "run",
                    "--project",
                    "tools/piper",
                    "python",
                    "-m",
                    "piper_sample_generator",
                    text,
                ]
                + (["--phoneme-input"] if phonemes else [])
                + [
                    "--length-scales",
                    *map(str, LENGTH_SCALES),
                    "--noise-scales",
                    *map(str, NOISE_SCALES),
                    "--noise-scale-ws",
                    *map(str, NOISE_SCALE_WS),
                    "--max-samples",
                    str(count),
                    "--batch-size",
                    "100",
                    "--output-dir",
                    output_dir,
                    "--model",
                    voice_model["model_path"],
                ]
            )
        elif voice_model["type"] == "kokoro":
            # Clips that already exist are skipped.
            run(
                [
                    "uv",
                    "run",
                    "--project",
                    "tools/kokoro",
                    "python",
                    "tools/kokoro/generate.py",
                    text,
                    "--count",
                    str(count),
                    "--output-dir",
                    output_dir,
                ]
            )
        else:
            raise ValueError(f"unknown voice model type: {voice_model['type']}")

    def trim_clips(samples_dir, counts):
        """Delete clips past each voice model's count, left over from an earlier run with a
        bigger one. The generators number their clips from 0, so those extra clips would
        still be in the folder and trained on. `counts` maps a voice model name to its count."""
        removed = 0
        for voice_model in voice_models:
            pattern = re.compile(
                re.escape(CLIP_PREFIXES[voice_model["type"]]) + r"(\d+)"
            )
            for path in (Path(samples_dir) / voice_model["name"]).glob("*.wav"):
                match = pattern.fullmatch(path.stem)
                if match and int(match.group(1)) >= counts[voice_model["name"]]:
                    path.unlink()
                    removed += 1
        print(f"{samples_dir}: removed {removed} clips past the budget")

    def clips_dir(samples_dir, voice_model):
        return os.path.join(samples_dir, voice_model["name"])

    return clips_dir, extract_zip, generate_clips, run, trim_clips


@app.cell
def _(piper_model_dir, voice_models):
    # Downloads the Piper voice models. Files already in piper_model_dir are skipped if they
    # match their SHA-256, and downloaded again if they don't.
    for _voice_model in voice_models:
        if _voice_model["type"] != "piper":
            continue
        for _file in ("model", "metadata"):
            pooch.retrieve(
                _voice_model[f"{_file}_url"],
                known_hash=f"sha256:{_voice_model[f'{_file}_sha256']}",
                fname=os.path.basename(_voice_model[f"{_file}_path"]),
                path=piper_model_dir,
                progressbar=True,
            )
    return


@app.cell
def _(generate_clips, target_words, voice_models):
    # Generates 1 sample of the target word with each voice model for manual verification.
    # Each model's first wake word variant is used.
    # Kokoro's pronunciation is spelled out by hand, so listen to it before generating more.

    _players = []
    for _voice_model in voice_models:
        _check_dir = f"data/voice_check/{_voice_model['name']}"
        generate_clips(
            _voice_model,
            target_words[_voice_model["type"]],
            1,
            _check_dir,
            phonemes=True,
        )
        _players.append(
            mo.vstack(
                [
                    mo.md(f"**{_voice_model['name']}**"),
                    mo.audio(next(Path(_check_dir).glob("*.wav"))),
                ]
            )
        )
    mo.vstack(_players)
    return


@app.cell
def _(
    SAMPLES_DIR,
    clips_dir,
    generate_clips,
    target_words,
    trim_clips,
    voice_models,
):
    # Generates a larger amount of wake word samples.
    # Start here when trying to improve your model.
    # See https://github.com/rhasspy/piper-sample-generator for the full set of
    # parameters. In particular, experiment with noise-scales and noise-scale-ws,
    # generating negative samples similar to the wake word, and generating many more
    # wake word samples, possibly with different phonetic pronunciations.
    #
    # Each voice model makes the number of clips in its "samples" (see voice_models above),
    # in its own folder under SAMPLES_DIR.

    for _voice_model in voice_models:
        generate_clips(
            _voice_model,
            target_words[_voice_model["type"]],
            _voice_model["samples"],
            clips_dir(SAMPLES_DIR, _voice_model),
            phonemes=True,
        )

    trim_clips(SAMPLES_DIR, {m["name"]: m["samples"] for m in voice_models})
    return


@app.cell
def _():
    # Helpers for the augmentation downloads in the next cell. hub_clips and zip_clips each
    # yield a source's clips one by one, and only start downloading when the first clip is
    # read. A clip is a dict with its file name ("path") and its encoded audio ("bytes").
    import datasets
    from scipy.io import wavfile
    from tqdm.notebook import tqdm

    _audio_feature = datasets.Audio(sampling_rate=16_000)

    def hub_clips(repo, revision, **kwargs):
        """Clips of a Hugging Face audio dataset, streamed without saving the original."""
        dataset = datasets.load_dataset(
            repo, revision=revision, split="train", streaming=True, **kwargs
        )
        for row in dataset.decode(False):
            yield row["audio"]

    def zip_clips(repo, revision, file_name, download_dir):
        """Clips of a zip of mp3 files in a Hugging Face repo. The zip is kept in
        `download_dir` and read without extracting it. Streaming it is far too slow."""
        zip_path = hf_hub_download(
            repo,
            file_name,
            repo_type="dataset",
            revision=revision,
            local_dir=download_dir,
        )
        with ZipFile(zip_path) as archive:
            for name in archive.namelist():
                if name.endswith(".mp3"):
                    yield {"path": name, "bytes": archive.read(name)}

    def save_wav(clip, output_dir):
        """Save a clip as a 16 kHz mono 16-bit PCM wav file, keeping its file name."""
        samples = _audio_feature.decode_example(clip).get_all_samples()
        data = samples.data.numpy().mean(axis=0)  # average the channels
        data = (data * 32767).clip(-32768, 32767).astype(np.int16)
        name = Path(clip["path"]).with_suffix(".wav").name
        wavfile.write(os.path.join(output_dir, name), samples.sample_rate, data)

    return hub_clips, save_wav, tqdm, zip_clips


@app.cell
def _(hub_clips, save_wav, tqdm, zip_clips):
    # Downloads the audio that the augmenter below mixes into the generated clips, so they
    # sound like they were recorded in a real room. This can be slow!
    # Borrowed from openWakeWord's automatic_model_training.ipynb, accessed March 4, 2024

    # **Important note!** The data downloaded here has a mixture of difference
    # licenses and usage restrictions. As such, any custom models trained with this
    # data should be considered as appropriate for **non-commercial** personal use only.

    # AudioSet comes in shards, each a ~700 MB Parquet file of 10 s clips. Add more shard
    # names (00 to 37) for more background variety. For full-scale training, it's recommended
    # to use the entire dataset, and even potentially combine it with other background noise
    # datasets (e.g., FSD50k, Freesound, etc.)
    AUDIOSET_SHARDS = [f"{i:02d}" for i in range(1, 10)]  # shards 01 to 09

    # To add a source, add a line here: (output folder, name, clips). If its folder is new,
    # also add the folder to the augmenter's background_paths below.
    _sources = [
        # Room echo: MIT's recordings of how real rooms and other places reverberate (room
        # impulse responses, RIRs). Used by the augmenter's "RIR" step, through impulse_paths.
        # https://huggingface.co/datasets/davidscripka/MIT_environmental_impulse_responses
        (
            "data/augmentations/mit_rirs",
            "mit_rirs",
            hub_clips(
                "davidscripka/MIT_environmental_impulse_responses",
                "b824a1ef2821f112fda0b9cb26e4278c62b425bb",
            ),
        ),
        # Background music: songs from the Free Music Archive (a third-party extra small set).
        # Used by the augmenter's "AddBackgroundNoise" step, through background_paths.
        # https://github.com/mdeff/fma
        (
            "data/augmentations/fma_16k",
            "fma_xs",
            zip_clips(
                "mchl914/fma_xsmall",
                "bfef24fd1e1334e4631b917c98e0dbc3dd653ab2",
                "fma_xs.zip",
                download_dir="data/augmentations/fma",
            ),
        ),
        # Background noise: AudioSet's everyday sounds from YouTube, such as speech, animals,
        # vehicles and household noise (balanced training split). Used like the music above.
        # https://research.google.com/audioset/dataset/index.html
        *(
            (
                "data/augmentations/audioset_16k",
                f"bal_train-{_shard}",
                hub_clips(
                    "agkphysics/AudioSet",
                    "0c609e8302cf139307f639c57652032af0a88041",
                    data_files={"train": f"data/bal_train/{_shard}.parquet"},
                ),
            )
            for _shard in AUDIOSET_SHARDS
        ),
    ]

    # Once all of a source's clips are saved, an empty marker file, .done-<name>, is written
    # to its output folder. A source with a marker is skipped. An interrupted source has no
    # marker, so it starts over and overwrites its clips. To download a source again (for
    # example after changing its revision), delete its marker.
    for _output_dir, _name, _clips in _sources:
        _marker = Path(_output_dir, f".done-{_name}")
        if _marker.exists():
            print(f"{_name}: already downloaded, skipping")
            continue
        os.makedirs(_output_dir, exist_ok=True)
        for _clip in tqdm(_clips, desc=_name):
            save_wav(_clip, _output_dir)
        _marker.touch()
    return


@app.cell
def _(SAMPLES_DIR):
    # Sets up the augmentations.
    # To improve your model, experiment with these settings and use more sources of
    # background clips.

    from microwakeword.audio.augmentation import Augmentation
    from microwakeword.audio.clips import Clips
    from microwakeword.audio.spectrograms import SpectrogramGeneration

    clips = Clips(
        input_directory=SAMPLES_DIR,
        # One folder per voice model (SAMPLES_DIR/<name>/).
        file_pattern="*/*.wav",
        max_clip_duration_s=None,
        remove_silence=False,
        random_split_seed=10,
        split_count=0.1,
    )
    augmenter = Augmentation(
        augmentation_duration_s=3.2,
        augmentation_probabilities={
            "SevenBandParametricEQ": 0.1,
            "TanhDistortion": 0.1,
            "PitchShift": 0.1,
            "BandStopFilter": 0.1,
            "AddColorNoise": 0.1,
            "AddBackgroundNoise": 0.75,
            "Gain": 1.0,
            "RIR": 0.5,
        },
        impulse_paths=["data/augmentations/mit_rirs"],
        background_paths=[
            "data/augmentations/fma_16k",
            "data/augmentations/audioset_16k",
        ],
        background_min_snr_db=-5,
        background_max_snr_db=10,
        min_jitter_s=0.195,
        max_jitter_s=0.205,
    )
    return Clips, SpectrogramGeneration, augmenter, clips


@app.cell
def _(augmenter, clips):
    # Augment a random clip and play it back to verify it works well

    from microwakeword.audio.audio_utils import save_clip

    _random_clip = clips.get_random_clip()
    _augmented_clip = augmenter.augment_clip(_random_clip)
    save_clip(_augmented_clip, "data/augmented_clip.wav")

    mo.audio(Path("data/augmented_clip.wav"))
    return


@app.cell
def _(SpectrogramGeneration, augmenter, clips):
    # Augment samples and save the training, validation, and testing sets.
    # Validating and testing samples generated the same way can make the model
    # benchmark better than it performs in real-word use. Use real samples or TTS
    # samples generated with a different TTS engine to potentially get more accurate
    # benchmarks.
    # The wake word clips here are a mix of all the voice models, split at random, so the
    # validation and testing sets contain every engine.

    from typing import TypedDict
    from mmap_ninja.ragged import RaggedMmap

    class Split(TypedDict):
        name: str
        path: str
        repetition: int
        slide_frames: int
        step_ms: int

    FEATURES_DIR = "data/generated_augmented_features"
    splits: list[Split] = [
        {
            "name": "train",
            "path": "training",
            "repetition": 2,
            # Uses the same spectrogram repeatedly, just shifted over by one frame.
            # This simulates the streaming inferences while training/validating in nonstreaming mode.
            "slide_frames": 10,
            "step_ms": 10,
        },
        {
            "name": "validation",
            "path": "validation",
            "repetition": 1,
            "slide_frames": 10,
            "step_ms": 10,
        },
        {
            "name": "test",
            "path": "testing",
            "repetition": 1,
            # The testing set uses the streaming version of the model, so no artificial repetition is necessary
            "slide_frames": 1,
            "step_ms": 10,
        },
    ]

    for _split in splits:
        _output_path = os.path.join(FEATURES_DIR, _split["path"])
        os.makedirs(_output_path, exist_ok=True)

        _spectrograms = SpectrogramGeneration(
            clips=clips,
            augmenter=augmenter,
            slide_frames=_split["slide_frames"],
            step_ms=_split["step_ms"],
        )
        _generator = _spectrograms.spectrogram_generator(
            split=_split["name"], repeat=_split["repetition"]
        )

        RaggedMmap.from_generator(
            out_dir=os.path.join(_output_path, "wakeword_mmap"),
            sample_generator=_generator,
            batch_size=100,
            verbose=True,
        )
    return RaggedMmap, splits


@app.cell
def _(extract_zip):
    # Downloads pre-generated spectrogram features (made for microWakeWord in
    # particular) for various negative datasets. This can be slow!
    # Each step is skipped if its result is already on disk:
    #   - extracted folder has files -> skip download and unzip
    #   - zip matches the repo's     -> skip download, only unzip
    # To force a fresh download, delete the folder and its zip in NEGATIVE_DATASETS_DIR.

    NEGATIVE_DATASETS_REPO = "kahrendt/microwakeword"
    NEGATIVE_DATASETS_REVISION = "0da95f94302ca2f4aae3b18fc6560fa6d2bba3d1"
    NEGATIVE_DATASETS_DIR = "data/negative_datasets"
    NEGATIVE_DATASETS = ["dinner_party", "dinner_party_eval", "no_speech", "speech"]

    for _name in NEGATIVE_DATASETS:
        # Each zip contains a single top-level folder named after the zip
        _extracted_dir = os.path.join(NEGATIVE_DATASETS_DIR, _name)
        if os.path.isdir(_extracted_dir) and os.listdir(_extracted_dir):
            print(f"{_name}: already extracted to {_extracted_dir}, skipping")
            continue

        _zip_path = hf_hub_download(
            NEGATIVE_DATASETS_REPO,
            f"{_name}.zip",
            repo_type="dataset",
            revision=NEGATIVE_DATASETS_REVISION,
            local_dir=NEGATIVE_DATASETS_DIR,
        )
        extract_zip(_zip_path, _extracted_dir)
    return


@app.cell
def _(clips_dir, generate_clips, trim_clips, voice_models):
    # Generates near-miss negatives: everyday phrases that sound a bit like the wake
    # word (e.g. "okay thanks", "okay class", "glad to hear it"). They are trained on
    # as negatives so the model learns that "okay GLaDOS" is more than "okay ...".
    #
    # The phrases are in near_miss_phrases.txt. Phrases for testing live in
    # near_miss_holdout.txt and are never trained on. After training, check a model
    # against them with `uv run python tools/near_miss_check.py`.

    NEAR_MISS_PHRASES = "near_miss_phrases.txt"
    NEAR_MISS_SAMPLES_DIR = "data/near_miss_samples"
    # The features for these clips take about 8 GB per 10,000 clips (the wake word
    # clips take about 0.8 MB each). More clips add more voices per phrase, not more phrases.
    # Training sees each near-miss clip many times, so a small set gets memorized (the model
    # learns those voices, not the sound-alike). 20,000 clips, sampled at 1.0 in the config
    # cell, gives each near-miss spectrogram about twice the reuse of a wake word one.
    NEAR_MISS_SAMPLES = 20_000
    # Split between the voice models in the same proportions as their wake word "samples".
    near_miss_counts = {
        m["name"]: round(
            NEAR_MISS_SAMPLES * m["samples"] / sum(v["samples"] for v in voice_models)
        )
        for m in voice_models
    }
    # Rounding can leave the total off by one or two. The last voice model absorbs it.
    near_miss_counts[voice_models[-1]["name"]] += NEAR_MISS_SAMPLES - sum(
        near_miss_counts.values()
    )

    os.makedirs(NEAR_MISS_SAMPLES_DIR, exist_ok=True)
    # The generators read one prompt per line and clip i says line i % (number of lines), so
    # turn each phrase into 6 x its "*N" weight lines. Comments, group headers and weights are
    # dropped. The wake word is spoken with "?", "!", "." and "okay, ..." variants, so the
    # near-misses get the same mix of them: plain text with one intonation would let the
    # model tell wake word from near-miss by the intonation alone.
    _weighted_phrases = []
    for _line in Path(NEAR_MISS_PHRASES).read_text(encoding="utf-8").splitlines():
        _line = _line.strip()
        if not _line or _line.startswith("#"):
            continue
        _match = re.fullmatch(r"(.+?)\s+\*(\d+)", _line)
        _weighted_phrases.append(
            (_match.group(1), int(_match.group(2))) if _match else (_line, 1)
        )

    _prompts = []
    for _phrase, _weight in _weighted_phrases:
        _comma = re.sub(r"^okay ", "okay, ", _phrase)
        _capital = _phrase[0].upper() + _phrase[1:]
        _ways = list(
            dict.fromkeys(
                [
                    _phrase,
                    _phrase + "?",
                    _comma + "!",
                    _capital + ".",
                    _comma,
                    _phrase + "!",
                ]
            )
        )
        _prompts += [_ways[i % len(_ways)] for i in range(6 * _weight)]
    # Shuffled (the same way every time) so neighbouring clips are different phrases, and a
    # phrase doesn't always land on the same Piper noise/length combination.
    random.Random(0).shuffle(_prompts)

    # Kokoro skips clips that already exist, so after the phrases change, the old clips would
    # stay and be trained on next to the new ones. Refuse to continue until they are deleted.
    _fingerprint = hashlib.sha256("\n".join(_prompts).encode()).hexdigest()
    _fingerprint_path = Path(NEAR_MISS_SAMPLES_DIR) / ".phrases_sha256"
    _has_clips = any(Path(NEAR_MISS_SAMPLES_DIR).glob("*/*.wav"))
    if _has_clips and (
        not _fingerprint_path.exists() or _fingerprint_path.read_text() != _fingerprint
    ):
        raise RuntimeError(
            f"The clips in {NEAR_MISS_SAMPLES_DIR} were made from different near-miss "
            f"phrases. Delete {NEAR_MISS_SAMPLES_DIR} and data/near_miss_features, then run "
            "this cell again."
        )

    _phrases_file = "data/near_miss_phrases.txt"
    Path(_phrases_file).write_text("\n".join(_prompts) + "\n", encoding="utf-8")
    print(
        f"{len(_weighted_phrases)} phrases, {len(_prompts)} prompts, {NEAR_MISS_SAMPLES} clips"
    )

    # Same voices and settings as the wake word samples. Plain text, not phonemes.
    for _voice_model in voice_models:
        generate_clips(
            _voice_model,
            _phrases_file,
            near_miss_counts[_voice_model["name"]],
            clips_dir(NEAR_MISS_SAMPLES_DIR, _voice_model),
        )

    trim_clips(NEAR_MISS_SAMPLES_DIR, near_miss_counts)
    _fingerprint_path.write_text(_fingerprint)
    return (NEAR_MISS_SAMPLES_DIR,)


@app.cell
def _(
    Clips,
    NEAR_MISS_SAMPLES_DIR,
    RaggedMmap,
    SpectrogramGeneration,
    augmenter,
    splits: "list[Split]",
):
    # Augment the near-miss clips and save the training, validation and testing sets.
    # Same augmentation, splits and spectrogram settings as the wake word clips (the
    # `augmenter` and `splits` from the cells above), so the model cannot tell the
    # two apart by how they were made.

    NEAR_MISS_FEATURES_DIR = "data/near_miss_features"

    near_miss_clips = Clips(
        input_directory=NEAR_MISS_SAMPLES_DIR,
        file_pattern="*/*.wav",
        max_clip_duration_s=1.8,
        remove_silence=False,
        random_split_seed=10,
        split_count=0.1,
    )

    for _split in splits:
        _output_path = os.path.join(NEAR_MISS_FEATURES_DIR, _split["path"])
        os.makedirs(_output_path, exist_ok=True)

        _spectrograms = SpectrogramGeneration(
            clips=near_miss_clips,
            augmenter=augmenter,
            slide_frames=_split["slide_frames"],
            step_ms=_split["step_ms"],
        )
        _generator = _spectrograms.spectrogram_generator(
            split=_split["name"], repeat=_split["repetition"]
        )

        RaggedMmap.from_generator(
            out_dir=os.path.join(_output_path, "near_miss_mmap"),
            sample_generator=_generator,
            batch_size=100,
            verbose=True,
        )
    return


@app.cell
def _():
    # Save a yaml config that controls the training process
    # These hyperparamters can make a huge different in model quality.
    # Experiment with sampling and penalty weights and increasing the number of
    # training steps.

    # Name of this run. Its files go to output/<RUN_NAME>/. Training from scratch deletes
    # that folder if it already exists, so use a new name for every run to keep the old one.
    RUN_NAME = "05-fast-loader"

    config = {
        "window_step_ms": 10,
        "train_dir": f"output/{RUN_NAME}",
        # Each feature_dir should have at least one of the following folders with this structure:
        #  training/
        #    ragged_mmap_folders_ending_in_mmap
        #  testing/
        #    ragged_mmap_folders_ending_in_mmap
        #  testing_ambient/
        #    ragged_mmap_folders_ending_in_mmap
        #  validation/
        #    ragged_mmap_folders_ending_in_mmap
        #  validation_ambient/
        #    ragged_mmap_folders_ending_in_mmap
        #
        #  sampling_weight: Weight for choosing a spectrogram from this set in the batch
        #  penalty_weight: Penalizing weight for incorrect predictions from this set
        #  truth: Boolean whether this set has positive samples or negative samples
        #  truncation_strategy = If spectrograms in the set are longer than necessary for training, how are they truncated
        #       - random: choose a random portion of the entire spectrogram - useful for long negative samples
        #       - truncate_start: remove the start of the spectrogram
        #       - truncate_end: remove the end of the spectrogram
        #       - split: Split the longer spectrogram into separate spectrograms offset by 100 ms. Only for ambient sets
        "features": [
            {
                "features_dir": "data/generated_augmented_features",
                "sampling_weight": 3.0,
                "penalty_weight": 1.0,
                "truth": True,
                "truncation_strategy": "truncate_start",
                "type": "mmap",
            },
            {
                "features_dir": "data/negative_datasets/speech",
                "sampling_weight": 10.0,
                "penalty_weight": 1.0,
                "truth": False,
                "truncation_strategy": "random",
                "type": "mmap",
            },
            {
                "features_dir": "data/negative_datasets/dinner_party",
                "sampling_weight": 10.0,
                "penalty_weight": 1.0,
                "truth": False,
                "truncation_strategy": "random",
                "type": "mmap",
            },
            {
                "features_dir": "data/negative_datasets/no_speech",
                "sampling_weight": 5.0,
                "penalty_weight": 1.0,
                "truth": False,
                "truncation_strategy": "random",
                "type": "mmap",
            },
            {
                # Everyday phrases that sound a bit like the wake word, trained on as negatives.
                # Sampled less than the wake word clips (1.0 vs 3.0): there are far fewer
                # unique near-miss clips, and at equal weights each is drawn ~10x as often as a
                # wake word clip, which gets memorized. They are the hardest negatives, so a
                # mistake on one costs more than on other negatives.
                "features_dir": "data/near_miss_features",
                "sampling_weight": 1.0,
                "penalty_weight": 1.5,
                "truth": False,
                "truncation_strategy": "truncate_start",
                "type": "mmap",
            },
            {
                # Only used for validation and testing
                "features_dir": "data/negative_datasets/dinner_party_eval",
                "sampling_weight": 0.0,
                "penalty_weight": 1.0,
                "truth": False,
                "truncation_strategy": "split",
                "type": "mmap",
            },
        ],
        # Number of training steps in each iteration - various other settings are configured as lists that correspond to different steps
        # Three stages: a long run at the full learning rate, then two short ones at 10x and 100x
        # lower so the weights settle instead of jittering. The last two stages are 10% each.
        # Scale this with batch size.
        "training_steps": [30_000, 20_000, 10_000, 10_000],
        # Penalizing weight for incorrect class predictions - lists that correspond to training steps
        # With CLASS_WEIGHTS = "upstream" in the training cell, these barely change training, so
        # comparing class weights needs CLASS_WEIGHTS = "per_sample" (see the training cell).
        "positive_class_weight": [1],
        # Changing the weights shifts scores, so re-pick the probability cutoff from the new ROC.
        # Negative class weight per training stage (80k / 10k / 10k steps). A/B test with everything
        # else held fixed, judged on real recordings rather than the synthetic validation set:
        #   [20, 20, 20]  control: flat 20, the upstream default (what runs 1 and 2 used)
        #   [20, 25, 30]  candidate: gentle ramp of about x1.25 per stage, in line with community
        #                 logs (e.g. malonestar/custom-micro-wake-word-model went 40->50 and 50->60,
        #                 and judged 60->75 too aggressive). Run 3's 20/40/80 was steeper than any usage found.
        "negative_class_weight": [2],
        # Learning rates for Adam optimizer - list that corresponds to training steps
        "learning_rates": [0.01, 0.001, 0.0001, 0.00001],
        # 512 is well below the gradient noise scale measured on run 05's checkpoints (about
        # 2,000 to 4,000 from step 500, and larger later), so a bigger batch cuts the steps
        # needed without wasting examples. Changing it means re-checking the learning rate.
        "batch_size": 512,
        # SpecAugment - lists that correspond to training steps. Each training spectrogram gets
        # time_mask_count blocks of up to time_mask_max_size frames (10 ms each) zeroed, and
        # freq_mask_count blocks of up to freq_mask_max_size mel bins zeroed. Validation is
        # never masked. Runs 1 to 5 had these all at 0, and their train loss fell steadily
        # while validation loss flattened (a 5 to 10 times gap): the model was memorizing the
        # training clips. Masking is the regularizer against that, so compare this run's
        # train and validation loss gap with run 05's. All 0 turns it off.
        "time_mask_max_size": [5],
        "time_mask_count": [2],
        "freq_mask_max_size": [3],
        "freq_mask_count": [2],
        # Test the validation sets after every this many steps. Halved from 500 with the batch
        # size doubling, so there are as many validations (and checkpoints) per run as before.
        "eval_step_interval": 250,
        # Maximum length of wake word that the streaming model will accept
        "clip_duration_ms": 1500,
        # The best model weights are chosen first by minimizing the specified minimization metric below the specified target_minimization
        # Once the target has been met, it chooses the maximum of the maximization metric. Set 'minimization_metric' to None to only maximize
        # Available metrics:
        #   - "loss" - cross entropy error on validation set
        #   - "accuracy" - accuracy of validation set
        #   - "recall" - recall of validation set
        #   - "precision" - precision of validation set
        #   - "false_positive_rate" - false positive rate of validation set
        #   - "false_negative_rate" - false negative rate of validation set
        #   - "ambient_false_positives" - count of false positives from the split validation_ambient set
        #   - "ambient_false_positives_per_hour" - estimated number of false positives per hour on the split validation_ambient set
        "target_minimization": 0.9,
        # Set to None to disable
        "minimization_metric": None,
        "maximization_metric": "average_viable_recall",
    }

    with open("training_parameters.yaml", "w") as _file:
        yaml.dump(config, _file)
    return (config,)


@app.cell
def _(config, run):
    # Trains a model, then quantizes and converts the best weights to a streaming version
    # suitable for on-device detection, and tests it.
    # Interrupt the cell to stop it. It will resume if stopped and RESTORE_CHECKPOINT is True,
    # but it will start over at the configured training steps in the yaml file.
    # Set TRAIN = False to only convert and test the best-weighted model.
    #
    # Training runs tools/fast_train.py, which trains like microWakeWord's own
    # `python -m microwakeword.model_train_eval --train 1` but keeps the GPU busy: worker
    # processes build the training batches ahead of time, and the validation sets are read
    # once and kept in memory instead of being read from disk at every validation.
    # Every 100 steps it prints the training speed and how much of the time it waited for
    # batches, and each validation's log line says how long it took.
    # Converting and testing run microwakeword.model_train_eval itself.

    TRAIN = True
    RESTORE_CHECKPOINT = False
    # Processes that build the training batches. If the progress line shows the training loop
    # waiting for batches much of the time, use more. Each takes about 100 MB of memory.
    WORKERS = 16
    # How positive_class_weight and negative_class_weight are applied:
    #   "upstream"    The way microwakeword.train applies them, so runs compare with earlier
    #                 ones. It multiplies the penalty weights, shape (batch,), by the class
    #                 weights, shape (batch, 1), which broadcasts to a batch x batch matrix,
    #                 and Keras reduces that to mean(class weight) * mean(loss). So the whole
    #                 batch's loss is scaled by one number instead of each sample being
    #                 weighted, and Adam divides that scale out: the class weights have almost
    #                 no effect.
    #   "per_sample"  Each sample's loss is weighted by its class weight. A negative weight of
    #                 20 then really makes a false positive cost 20 times a missed wake word,
    #                 which moves the model's scores a lot, so choose the weights again.
    CLASS_WEIGHTS = "per_sample"

    # The model. Training and converting both take these.
    MODEL_ARGS = [
        "mixednet",
        "--pointwise_filters",
        "64,64,64,64",
        "--repeat_in_block",
        "1, 1, 1, 1",
        "--mixconv_kernel_sizes",
        "[5], [7,11], [9,15], [23]",
        "--residual_connection",
        "0,0,0,0",
        "--first_conv_filters",
        "32",
        "--first_conv_kernel_size",
        "5",
        "--stride",
        "3",
    ]

    # TensorFlow 2.21 does not find the pip-installed libcusolver on its own.
    _cusolver_lib = (
        Path.cwd() / ".venv/lib/python3.10/site-packages/nvidia/cusolver/lib"
    )
    os.environ["LD_LIBRARY_PATH"] = (
        f"{_cusolver_lib}:{os.environ.get('LD_LIBRARY_PATH', '')}"
    )

    # Training from scratch needs an empty train_dir (the script refuses to start
    # otherwise), so a folder left by an earlier run with the same RUN_NAME is deleted
    # first. Give the run a new RUN_NAME in the config cell to keep the old one, or set
    # RESTORE_CHECKPOINT = True to resume from it. Nothing checks whether a training run is
    # still using the folder, so make sure none is before running this cell.
    if TRAIN and not RESTORE_CHECKPOINT:
        _train_dir = Path(config["train_dir"]).resolve()
        if _train_dir.exists():
            # Only a run folder directly under output/ is deleted, so a stale config
            # can't delete anything else.
            if _train_dir.parent != Path("output").resolve():
                raise RuntimeError(
                    f"Refusing to delete {_train_dir}: it is not a run folder directly under output/"
                )
            print(f"Deleting {_train_dir} (an earlier run with this RUN_NAME)")
            shutil.rmtree(_train_dir)

    if TRAIN:
        run(
            [
                "uv",
                "run",
                "python",
                "tools/fast_train.py",
                "--training_config=training_parameters.yaml",
                "--restore_checkpoint",
                str(int(RESTORE_CHECKPOINT)),
                "--workers",
                str(WORKERS),
                "--class_weights",
                CLASS_WEIGHTS,
                *MODEL_ARGS,
            ]
        )

    # Converts and tests the best weights. "--train 0" tells model_train_eval to skip its own
    # training, which fast_train.py above replaces, so TRAIN and RESTORE_CHECKPOINT don't apply
    # to this step. The quantized streaming model goes to
    # output/<RUN_NAME>/tflite_stream_state_internal_quant/.
    run(
        [
            "uv",
            "run",
            "python",
            "-m",
            "microwakeword.model_train_eval",
            "--training_config=training_parameters.yaml",
            "--train",
            "0",
            "--test_tf_nonstreaming",
            "0",
            "--test_tflite_nonstreaming",
            "0",
            "--test_tflite_nonstreaming_quantized",
            "0",
            "--test_tflite_streaming",
            "0",
            "--test_tflite_streaming_quantized",
            "1",
            "--use_weights",
            "best_weights",
            *MODEL_ARGS,
        ]
    )

    # For docker workflow:
    # docker run --gpus all \
    #   --rm -i --device=/dev/dxg \
    #   -v /usr/lib/wsl:/usr/lib/wsl:ro \
    #   -v "$(pwd)":"$(pwd)" \
    #   -w "$(pwd)" \
    #   tensorflow/tensorflow:2.16.2-gpu \
    #   python train.py
    return


if __name__ == "__main__":
    app.run()
