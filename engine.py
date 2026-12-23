"""Voxtral Mini 3B with transformers: writes down speech, and answers questions."""
import gc
import os
import pathlib
import threading

os.environ["HF_HUB_OFFLINE"] = "1"   # everything is loaded from models/
os.environ["USE_HUB_KERNELS"] = "0"  # and no code is taken from the Hugging Face cache

import numpy as np
import soundfile as sf
import torch
from transformers import (AutoProcessor, BitsAndBytesConfig, StoppingCriteria, TextIteratorStreamer,
                          VoxtralForConditionalGeneration)

ROOT = pathlib.Path(__file__).resolve().parent
RATE = 16000

# 4-bit, except the parts that listen: they are small and quantizing them visibly hurts.
# The first LAYERS language layers can also stay in 16-bit (0.14 GB each): a bit better, if there is room.
LAYERS = int(os.environ.get("VOXTRAL_LAYERS") or 0)
KEEP = ["model.audio_tower", "model.multi_modal_projector", "lm_head",
        *(f"model.language_model.layers.{i}" for i in range(LAYERS))]

# Trick: asked to write down a short question, Voxtral often answers it instead. So short clips start
# with a recorded sentence, and the reply is started with its text: it is then already transcribing.
LEAD = {"fr": "Voici ce que la personne a dit.", "en": "Here is what the person said."}


class GpuFull(Exception):
    pass


class StopOn(StoppingCriteria):
    def __init__(self, *events):
        self.events = events

    def __call__(self, input_ids, scores, **kwargs):
        stop = any(e.is_set() for e in self.events)
        return torch.full((input_ids.shape[0],), stop, device=input_ids.device)


def embeddings_in_ram(model):
    """Looks words up on the CPU: saves 0.75 GB of GPU memory at no measurable cost."""
    layer = model.get_input_embeddings()
    table = layer.weight.data.cpu().pin_memory()
    layer.weight.data = torch.empty(0, dtype=table.dtype)
    layer.forward = lambda ids: torch.nn.functional.embedding(ids.cpu(), table).to("cuda")


def cut(samples, longest=180, margin=15):
    """Cuts a long recording in pieces of about 3 minutes, at quiet moments."""
    count = max(1, -(-len(samples) // (longest * RATE)))
    loudness = lambda at: abs(samples[at:at + RATE // 3]).mean()
    middles = [len(samples) * i // count for i in range(1, count)]
    cuts = [min(range(m - margin * RATE, m + margin * RATE, RATE // 10), key=loudness) for m in middles]
    return np.split(samples, cuts)


class Voxtral:
    def __init__(self, path):
        self.lock = threading.Lock()  # one generation at a time
        self.processor = AutoProcessor.from_pretrained(path)
        self.model = VoxtralForConditionalGeneration.from_pretrained(
            path, dtype=torch.bfloat16, device_map={"": 0}, quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                llm_int8_skip_modules=KEEP)).eval()
        embeddings_in_ram(self.model)
        torch.cuda.empty_cache()

    def transcribe(self, wav, language=None):
        """wav: path of a 16 kHz mono file. language: "fr", "en"... or None to detect it."""
        samples, _ = sf.read(wav, dtype="float32")
        lead = LEAD.get(language or "en") if len(samples) < 30 * RATE else None
        if lead:
            sound, _ = sf.read(ROOT / f"assets/lead_{language or 'en'}.wav", dtype="float32")
            samples = np.concatenate([sound, samples])
        texts = []
        for piece in cut(samples):
            inputs = self.processor.apply_transcription_request(
                audio=[piece], format=["wav"], sampling_rate=RATE, language=language,
                model_id="mistralai/Voxtral-Mini-3B-2507")
            if lead:
                tokenizer = self.processor.tokenizer.tokenizer.instruct_tokenizer.tokenizer
                start = torch.tensor([tokenizer.encode(lead, bos=False, eos=False)])
                inputs["input_ids"] = torch.cat([inputs["input_ids"], start], dim=1)
                inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
            texts.append(self.generate(inputs, 300 if lead else 8192, 0))
        return " ".join(texts)

    def chat(self, messages, max_tokens=1024, temperature=0.2):
        return self.generate(self.processor.apply_chat_template(messages), max_tokens, temperature)

    def stream(self, messages, stop, max_tokens=300, temperature=0.2):
        """Yields the answer in small pieces. Ends when `stop` is set or when the caller stops reading."""
        inputs = self.processor.apply_chat_template(messages)
        streamer = TextIteratorStreamer(self.processor.tokenizer, skip_prompt=True, skip_special_tokens=True)
        left, errors = threading.Event(), []

        def run():
            try:
                self.generate(inputs, max_tokens, temperature, streamer=streamer,
                              stopping_criteria=[StopOn(stop, left)])
            except Exception as e:
                errors.append(e)
                streamer.end()

        thread = threading.Thread(target=run)
        thread.start()
        try:
            yield from streamer
        finally:
            left.set()
            thread.join()
        if errors:
            raise errors[0]

    @torch.inference_mode()
    def generate(self, inputs, max_tokens, temperature, **options):
        inputs = inputs.to("cuda", dtype=torch.bfloat16)
        if temperature:
            options |= {"temperature": temperature, "top_p": 0.95}
        with self.lock:
            out = None
            try:
                out = self.model.generate(**inputs, max_new_tokens=max_tokens, do_sample=temperature > 0, **options)
            except torch.cuda.OutOfMemoryError:
                pass  # leave this block first: the exception keeps the memory in use
            # The other models share this GPU: do not sit on unused memory.
            if out is None:
                gc.collect()
            if torch.cuda.memory_reserved() - torch.cuda.memory_allocated() > 200 * 2**20:
                torch.cuda.empty_cache()
            if out is None:
                raise GpuFull("not enough GPU memory: close other GPU apps or use shorter audio")
        new = out[0, inputs["input_ids"].shape[1]:]
        return self.processor.tokenizer.decode(new, skip_special_tokens=True).strip()
