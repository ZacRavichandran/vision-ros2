#!/usr/bin/env python3

import base64
import io
import json
import subprocess
import tempfile
from enum import Enum
from typing import Optional, Tuple

import numpy as np
import torch
from PIL import Image
from transformers import (
    AutoProcessor,
    BitsAndBytesConfig,
    Gemma3ForConditionalGeneration,
    LlavaForConditionalGeneration,
    PaliGemmaForConditionalGeneration,
    VipLlavaForConditionalGeneration,
)


class SupportedModels(Enum):
    Llava3PhiMini = "xtuner/llava-phi-3-mini-hf"
    VipLlava = "llava-hf/vip-llava-7b-hf"
    Gemma3 = "google/gemma-3-4b-it"
    PaliGemma2 = "google/paligemma2-3b-mix-448"
    ClaudeFable = "claude-fable-5-1"


def load_quantized(model_class, model_id: str, quantize: bool, device: str,
                   dtype: torch.dtype = torch.float16):
    """Load a VLM, optionally quantized to 4-bit NF4 with double quantization.

    Both are set explicitly: BitsAndBytesConfig defaults to plain FP4.
    """
    kwargs = {"dtype": dtype, "low_cpu_mem_usage": True}
    # bitsandbytes 4-bit needs CUDA; on the CPU the model runs in `dtype` (bf16 for PaliGemma).
    quantize = quantize and device.startswith("cuda")

    if quantize:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
        # A quantized model cannot be moved after loading, so place it here.
        kwargs["device_map"] = {"": device}

    model = model_class.from_pretrained(model_id, **kwargs)
    return model if quantize else model.to(device)


def load_processor(model_id: str, config):
    """Load a processor, filling in fields older checkpoints leave unset.

    transformers counts image tokens from patch_size and
    vision_feature_select_strategy; older checkpoints (e.g.
    xtuner/llava-phi-3-mini-hf) omit them, so copy them from the model config.
    """
    processor = AutoProcessor.from_pretrained(model_id)
    if getattr(processor, "patch_size", None) is not None:
        return processor

    processor.patch_size = config.vision_config.patch_size
    strategy = getattr(config, "vision_feature_select_strategy", "default")
    processor.vision_feature_select_strategy = strategy
    # The CLIP CLS token, under either strategy ("default" drops it later).
    processor.num_additional_image_tokens = 1
    return processor


class VLMWrapper:
    def __init__(
        self,
        model: Optional[str] = SupportedModels.VipLlava,
        classes="parking lot, sidewalk, road, park, other",
        quantize: bool = True,
        device: str = "cuda:0",
    ) -> None:
        self.model = None

        if model == SupportedModels.Llava3PhiMini.value:
            self.model = LlavaPhi3(quantize=quantize, device=device)
        elif model == SupportedModels.Gemma3.value:
            self.model = Gemma3(model, quantize=quantize, device=device)
        elif model == SupportedModels.PaliGemma2.value:
            self.model = PaliGemma2(model, quantize=quantize, device=device)
        elif model == SupportedModels.VipLlava.value:
            self.model = VipLlava(quantize=quantize, device=device)
        elif model.startswith("claude-"):
            self.model = Claude(model)
        else:
            raise ValueError(f"{model} not supported.")

        self.classes = classes.split(",")

        self.scene_prompt = "You are a robot. Where are you currently standing? "

        for i, class_id in enumerate(self.classes):
            self.scene_prompt += f"({i+1}) {class_id}, "

        self.scene_prompt = self.scene_prompt[:-2] + ". "

        self.scene_prompt += "Focus on the nearest parts of the image. Provide a single number. Class id: "

        # Concrete examples get copied verbatim; an abstract template does not.
        self.open_scene_prompt = (
            "You are a robot. Describe where you are so you can plan. "
            "Provide your answer as a noun with a short description, "
            "for example '<room type> with <objects>'. Answer: "
        )

    def open_query(self, prompt: str, image: np.ndarray) -> str:
        img = Image.fromarray(image)
        output = self.model.infer(raw_prompt=prompt, raw_image=img, crop=False)

        return output

    def classify_scene(self, image: np.ndarray) -> Tuple[str, str]:
        img = Image.fromarray(image)
        output = self.model.infer(
            raw_prompt=self.scene_prompt, raw_image=img, crop=True
        )

        try:
            parsed = int(output.split("Class id:")[-1].strip())
            class_id = self.classes[parsed - 1]
        except:
            class_id = "unkown"

        return output, class_id

    def open_classify_scene(self, image: np.ndarray) -> Tuple[str, str]:
        img = Image.fromarray(image)
        output = self.model.infer(
            raw_prompt=self.open_scene_prompt, raw_image=img, crop=False
        )

        try:
            parsed = output.split("Answer:")[-1].strip()
        except:
            parsed = "unkown"

        return output, parsed


class LlavaPhi3:
    def __init__(self, quantize: bool = False, device: str = "cuda:0") -> None:
        model_id = "xtuner/llava-phi-3-mini-hf"
        self.device = device
        self.model = load_quantized(
            LlavaForConditionalGeneration, model_id, quantize, device
        )
        self.processor = load_processor(model_id, self.model.config)

    def infer(
        self, raw_prompt: str, raw_image: Image, crop: Optional[bool] = False
    ) -> str:
        prompt = self.format_prompt(prompt=raw_prompt)

        inputs = self.processor(
            text=prompt, images=raw_image, return_tensors="pt"
        ).to(self.device, torch.float16)

        output = self.model.generate(**inputs, max_new_tokens=200, do_sample=False)
        formatted_output = self.processor.decode(
            output[0][2:], skip_special_tokens=True
        )
        return formatted_output

    def format_prompt(self, prompt: str) -> str:
        return f"<|user|>\n<image>\n{prompt}\n<|assistant|>\n"


class VipLlava:
    def __init__(self, quantize: bool = True, device: str = "cuda:0") -> None:
        model_id = "llava-hf/vip-llava-7b-hf"
        self.device = device
        self.model = load_quantized(
            VipLlavaForConditionalGeneration, model_id, quantize, device
        )

        self.processor = load_processor(model_id, self.model.config)

    def infer(
        self, raw_prompt: str, raw_image: Image, crop: Optional[bool] = False
    ) -> str:
        conversation = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": raw_prompt,
                    },
                    {"type": "image"},
                ],
            },
        ]
        prompt = self.processor.apply_chat_template(
            conversation,
            add_generation_prompt=True,
            chat_template="{% for message in messages %}{% if message['role'] == 'system' %}{{ message['content'][0]['text'] }}{% elif message['role'] == 'user' %}{{ '###Human: '}}{% else %}{{ '###' + message['role'].title() + ': '}}{% endif %}{# Render all images first #}{% for content in message['content'] | selectattr('type', 'equalto', 'image') %}{{ '<image>\n' }}{% endfor %}{# Render all text next #}{% for content in message['content'] | selectattr('type', 'equalto', 'text') %}{{ content['text'] }}{% endfor %}{% endfor %}{% if add_generation_prompt %}{{ '###Assistant:' }}{% endif %}",
        )

        # model seems to respond better when top half of image is cropped, but this should be checked
        size = raw_image.size
        raw_image = raw_image.resize((640, 480), resample=0)

        if crop:
            size = raw_image.size
            top_half = size[1] // 2
            raw_image = raw_image.crop((0, top_half, 640, 480))

        inputs = self.processor(
            text=prompt, images=raw_image, return_tensors="pt"
        ).to(self.device, torch.float16)

        output = self.model.generate(**inputs, max_new_tokens=200, do_sample=False)
        formatted_output = self.processor.decode(
            output[0][2:], skip_special_tokens=True
        )
        # model provides some extra formatting which we don't want
        formatted_output = (
            formatted_output.replace("###Assistant:", "")
            .replace("(", "")
            .replace(")", "")
            .replace("#", "")
        )
        return formatted_output


class Gemma3:
    """Gemma 3 instruction-tuned. Computes in bfloat16: it overflows in float16."""

    STYLE = ("Answer in one or two short plain sentences about what is visible in the image. "
             "No preamble, no lists, no markdown.")

    def __init__(self, model_id: str, quantize: bool = True, device: str = "cuda:0") -> None:
        self.device = device
        self.model = load_quantized(
            Gemma3ForConditionalGeneration, model_id, quantize, device, dtype=torch.bfloat16
        )
        self.processor = AutoProcessor.from_pretrained(model_id)

    def infer(
        self, raw_prompt: str, raw_image: Image, crop: Optional[bool] = False
    ) -> str:
        if crop:  # the bottom half, as VipLlava does
            width, height = raw_image.size
            raw_image = raw_image.crop((0, height // 2, width, height))
        # Untold, it answers in paragraphs of markdown, which end up in the planner's prompt.
        messages = [
            {"role": "system", "content": [{"type": "text", "text": self.STYLE}]},
            {"role": "user", "content": [
                {"type": "image", "image": raw_image},
                {"type": "text", "text": raw_prompt},
            ]},
        ]
        inputs = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt",
        ).to(self.device, dtype=torch.bfloat16)
        prompt_len = inputs["input_ids"].shape[-1]
        with torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=200, do_sample=False)
        # Only the reply: the caller's split on the prompt then has nothing to strip.
        return self.processor.decode(output[0][prompt_len:], skip_special_tokens=True).strip()


class PaliGemma2:
    """PaliGemma 2 mix: takes task prefixes, not chat, and answers tersely.

    Unlike chat VLMs it rarely agrees with a question that assumes the object.
    """

    def __init__(self, model_id: str, quantize: bool = True, device: str = "cuda:0") -> None:
        self.device = device
        self.model = load_quantized(
            PaliGemmaForConditionalGeneration, model_id, quantize, device, dtype=torch.bfloat16
        )
        self.processor = AutoProcessor.from_pretrained(model_id)

    @staticmethod
    def task(prompt: str) -> str:
        """SPINE's free-form request as a PaliGemma task prefix."""
        text = prompt.strip().strip(".").strip().strip("'\"").strip()
        if "describe where you are" in text.lower():
            return "caption en"
        # It answers in a word; asking for reasons only makes it unanswerable.
        for tail in ("Answer yes or no, then why.", "Answer yes or no and then explain why.",
                     "Answer yes or no.", "then why."):
            text = text.replace(tail, "")
        return "answer en " + " ".join(text.split())

    def infer(
        self, raw_prompt: str, raw_image: Image, crop: Optional[bool] = False
    ) -> str:
        if crop:  # the bottom half, as VipLlava does
            width, height = raw_image.size
            raw_image = raw_image.crop((0, height // 2, width, height))
        task = self.task(raw_prompt)
        inputs = self.processor(
            text=f"<image>{task}", images=raw_image, return_tensors="pt"
        ).to(self.device, dtype=torch.bfloat16)
        prompt_len = inputs["input_ids"].shape[-1]
        with torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=80, do_sample=False)
        reply = self.processor.decode(output[0][prompt_len:], skip_special_tokens=True).strip()
        # Its captions run to a paragraph; SPINE wants "<room type> with <objects>".
        return reply.split(". ")[0].rstrip(".") + "." if task == "caption en" else reply


class Claude:
    """Claude through `claude -p` on the operator's Claude Code login, as SPINE's planner bridge uses it.

    Runs off the machine, so it takes no GPU or CPU; it needs the network and the `claude` CLI.
    """

    SYSTEM = ("You are the vision system of a robot. Answer questions about the camera image briefly, "
              "in plain sentences without markdown.")
    TIMEOUT_S = 120

    def __init__(self, model_id: str, effort: str = "low") -> None:
        self.model_id, self.effort = model_id, effort

    def argv(self) -> list:
        return ["claude", "-p", "--model", self.model_id, "--effort", self.effort, "--tools", "",
                "--strict-mcp-config",  # else every call carries the login's claude.ai connectors: ~190k tokens
                "--no-session-persistence", "--input-format", "stream-json",
                "--output-format", "stream-json", "--verbose", "--system-prompt", self.SYSTEM]

    @staticmethod
    def message(prompt: str, image: Image) -> str:
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        return json.dumps({"type": "user", "message": {"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                         "data": base64.standard_b64encode(buf.getvalue()).decode()}},
            {"type": "text", "text": prompt},
        ]}}) + "\n"

    def infer(self, raw_prompt: str, raw_image: Image, crop: Optional[bool] = False) -> str:
        if crop:  # the bottom half, as VipLlava does
            width, height = raw_image.size
            raw_image = raw_image.crop((0, height // 2, width, height))
        # An empty cwd keeps any repo's CLAUDE.md, settings and memory out of the prompt.
        with tempfile.TemporaryDirectory(prefix="vlm-claude-") as cwd:
            proc = subprocess.run(self.argv(), input=self.message(raw_prompt, raw_image), capture_output=True,
                                  text=True, cwd=cwd, timeout=self.TIMEOUT_S)
        events = [json.loads(line) for line in proc.stdout.splitlines() if line.startswith("{")]
        results = [e for e in events if e.get("type") == "result"]
        if proc.returncode or not results or results[-1].get("is_error"):
            detail = results[-1].get("result") if results else proc.stderr.strip()[:300]
            raise RuntimeError(f"claude failed ({proc.returncode}): {detail}")
        return str(results[-1].get("result", "")).strip()
