#!/usr/bin/env bash
# Installs everything in this folder. Safe to run again: it only downloads what is missing.
#   ./setup.sh           Voxtral and its voice (12 GB)
#   ./setup.sh --smart   also Gemma 4, for smart mode (14 GB more)
set -euo pipefail
cd "$(dirname "$0")"

for c in uv curl ffmpeg openssl tar sha256sum nvidia-smi; do
  command -v "$c" >/dev/null || { echo "missing command: $c" >&2; exit 1; }
done
uv sync --frozen
mkdir -p models/{voxtral-mini-3b,voxtral-tts,vad,gemma} crispasr llama.cpp run
[[ -f voxtral.env ]] || cp voxtral.env.example voxtral.env

# fetch URL FILE SHA256: versions are pinned, and every large file is checked.
fetch() {
  [[ -s $2 ]] && return
  echo "downloading $2"
  curl -fL --progress-bar --retry 5 -C - -o "$2.part" "$1"
  [[ -z ${3:-} ]] || sha256sum -c --quiet <<<"$3  $2.part"
  mv "$2.part" "$2"
}
HF=https://huggingface.co GH=https://github.com NPM=https://registry.npmjs.org

# Voxtral Mini 3B: listens and answers (Mistral, Apache-2.0)
V=$HF/mistralai/Voxtral-Mini-3B-2507/resolve/3060fe34b35ba5d44202ce9ff3c097642914f8f3 D=models/voxtral-mini-3b
for f in config.json generation_config.json preprocessor_config.json model.safetensors.index.json; do fetch $V/$f $D/$f; done
fetch $V/tekken.json $D/tekken.json 4aaf3836c2a5332f029ce85a7a62255c966f47b6797ef81dedd0ade9c862e4a8
fetch $V/model-00001-of-00002.safetensors $D/model-00001-of-00002.safetensors 1facdc4c5a0e84f2881a59c4756441b7030a1f1036b2124c117540408d0e5fe9
fetch $V/model-00002-of-00002.safetensors $D/model-00002-of-00002.safetensors 0a103ba715bc0d656e94bf79d637d4f8f0f4fe6d76fb1d4db7ee46c6b940f631

# Voxtral TTS in 4-bit: speaks (Mistral, CC BY-NC 4.0), and CrispASR, which runs it (MIT)
fetch $HF/cstr/voxtral-4b-tts-GGUF/resolve/aec6a93fb3a1dcb6c71ead7132ecc97a0a42cfa6/voxtral-4b-tts-q4_k.gguf \
  models/voxtral-tts/voxtral-4b-tts-q4_k.gguf 8cde56a6506dd78bf143352e96502e76d951ce506e9dfbeec92666c16bbed53b
if [[ ! -d crispasr/crispasr-linux-x86_64-cuda13 ]]; then
  fetch $GH/CrispStrobe/CrispASR/releases/download/v0.8.61/crispasr-linux-x86_64-cuda13.tar.gz \
    crispasr/build.tgz 0dc8f26fade208a5fdd87381f6b8ea35a7f76fecc718243ccc3badff4ff60db8
  tar xzf crispasr/build.tgz -C crispasr && rm crispasr/build.tgz
fi

# Silero voice detection, runs in the web page (MIT)
if [[ ! -s models/vad/ort.wasm.min.js ]]; then
  fetch $NPM/@ricky0123/vad-web/-/vad-web-0.0.31.tgz models/vad/vad.tgz d1a211cf1a2ed26297da52cc08de79e75d79838a274bfc6de546feb1f828c940
  fetch $NPM/onnxruntime-web/-/onnxruntime-web-1.31.1.tgz models/vad/ort.tgz bdccdb9fbb9ab537247c0c734e9b1d2b1b338b4f2a09faa58f0dc1cfa27c312c
  tar xzf models/vad/vad.tgz -C models/vad --strip-components=2 \
    package/dist/{bundle.min.js,vad.worklet.bundle.min.js,silero_vad_v5.onnx}
  tar xzf models/vad/ort.tgz -C models/vad --strip-components=2 \
    package/dist/{ort.wasm.min.js,ort-wasm-simd-threaded.mjs,ort-wasm-simd-threaded.wasm}
  rm models/vad/*.tgz
fi

# Gemma 4 26B in 4-bit: the answers of smart mode (Google, Apache-2.0), and llama.cpp, which runs it (MIT)
if [[ ${1:-} == --smart ]]; then
  fetch $HF/google/gemma-4-26B-A4B-it-qat-q4_0-gguf/resolve/d1c082be9cf3c8a514acf63b8761f4b41935842e/gemma-4-26B_q4_0-it.gguf \
    models/gemma/gemma-4-26B_q4_0-it.gguf 3eca3b8f6d7baf218a7dd6bba5fb59a56ee25fe2d567b6f5f589b4f697eca51d
  if [[ ! -d llama.cpp/llama-b13494 ]]; then
    fetch $GH/ggml-org/llama.cpp/releases/download/b13494/llama-b13494-bin-ubuntu-cuda-13.5-x64.tar.gz \
      llama.cpp/build.tgz 24f9759b71a07a7e4b3a1f410a58f224202a06fddb6de5d69bed42dd1464fa52
    tar xzf llama.cpp/build.tgz -C llama.cpp && rm llama.cpp/build.tgz
  fi
  echo "smart mode is installed: set VOXTRAL_SMART=1 in voxtral.env"
fi
echo "done. Start it with ./voxtral.sh start"
