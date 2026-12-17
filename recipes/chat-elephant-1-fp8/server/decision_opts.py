"""Multimodal (Text + Vision) Lossless (and opt-in FP8) DecisionEngine optimizations for Base Labs
System One models (elephant-1 / Qwen3.5 and bison-1 / Gemma-4) on NVIDIA DGX Spark (GB10, sm_121).
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoConfig, AutoProcessor, Qwen3_5ForConditionalGeneration
from transformers.cache_utils import DynamicCache, DynamicLayer, DynamicSlidingWindowLayer, LinearAttentionLayer
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

try:
    from transformers import Gemma4ForConditionalGeneration
    from transformers.models.gemma4.modeling_gemma4 import create_masks_for_vision_model, get_block_sequence_ids_for_mask
except ImportError:
    Gemma4ForConditionalGeneration = None
    create_masks_for_vision_model = None
    get_block_sequence_ids_for_mask = None

from qev import media as mmedia
from qev import readout as ro
from qev.answers import make_choice, make_noul, make_score
from qev.calibrate import Calibration, softmax
from qev.engine import BranchResult, EngineInfo, NONE_DESCRIPTION, NONE_OPTION
from qev.prompt import DEFAULT_STYLE, LETTERS, PROMPT_VERSION, SLOT_LABELS, PromptStyle, RenderedQuestion, build_messages, render_question
from qev.schema import Answer, ChoiceQuestion, SystemOneRequest, SystemOneResponse, Usage

log = logging.getLogger("decision_opts")
MARK = "QEV_PREFIX_MARK"


def resolve_readout_config(model_dir: str | Path) -> ro.ReadoutConfig:
    """Resolve ReadoutConfig, checking both `modeling_overrides` (elephant-1) and
    `baseten_modeling_overrides` (bison-1) in config.json alongside readout.json.
    """
    p = Path(model_dir)
    rpath = p / ro.CONFIG_FILE
    mpath = p / ro.MODEL_CONFIG_FILE
    fields = json.loads(rpath.read_text()) if rpath.exists() else {}
    if mpath.exists():
        raw = json.loads(mpath.read_text())
        overrides = raw.get("modeling_overrides") or raw.get("baseten_modeling_overrides")
        if overrides:
            mask = overrides["attention"]["full_attention"]
            attn = {v: k for k, v in ro.FULL_ATTENTION_MASK.items()}.get(mask)
            if attn is None:
                raise ValueError(f"unsupported full_attention override {mask!r} in {mpath}")
            if fields.get("attention", attn) != attn:
                raise ValueError(f"{rpath} says {fields['attention']!r} vs {mpath} {mask!r}")
            fields["attention"] = attn
    return ro.ReadoutConfig(**fields)


def _select_mm_cls(model_type: str):
    if model_type in {"qwen3_5", "qwen3_5_text"}:
        return Qwen3_5ForConditionalGeneration
    if model_type in {"gemma4", "gemma4_text"}:
        if Gemma4ForConditionalGeneration is None:
            raise RuntimeError("Gemma4ForConditionalGeneration requires transformers >= 5.22")
        return Gemma4ForConditionalGeneration
    raise ValueError(f"unsupported decision model_type: {model_type!r}")


def _materialize_nonpersistent_buffers(model: nn.Module, config: Any, text_config: Any, device: torch.device) -> None:
    """Recreate non-persistent buffers (language + vision rotary_emb, gemma4 embed_scale) after meta init."""
    inner = model.model
    lm = inner.language_model
    if hasattr(lm, "rotary_emb"):
        lm.rotary_emb = type(lm.rotary_emb)(text_config).to(device)
    emb = getattr(lm, "embed_tokens", None)
    if emb is not None and hasattr(emb, "scalar_embed_scale"):
        emb.embed_scale = nn.Buffer(torch.tensor(emb.scalar_embed_scale, device=device), persistent=False)

    vision_cfg = getattr(config, "vision_config", None)
    if vision_cfg is not None:
        if hasattr(inner, "visual") and hasattr(inner.visual, "rotary_emb"):
            inner.visual.rotary_emb = type(inner.visual.rotary_emb)(vision_cfg).to(device)
        if hasattr(inner, "vision_tower") and hasattr(inner.vision_tower, "encoder") and hasattr(inner.vision_tower.encoder, "rotary_emb"):
            inner.vision_tower.encoder.rotary_emb = type(inner.vision_tower.encoder.rotary_emb)(vision_cfg).to(device)


def fast_load_multimodal_model(model_path: str | Path, device: torch.device, dtype: torch.dtype = torch.bfloat16):
    """Load full multimodal (vision + language + lm_head) weights directly onto CUDA via safetensors assign=True."""
    p = Path(model_path)
    config = AutoConfig.from_pretrained(str(p), local_files_only=True, trust_remote_code=False)
    cls = _select_mm_cls(config.model_type)
    text_config = config.get_text_config()
    config._attn_implementation = "sdpa"
    text_config._attn_implementation = "sdpa"
    if getattr(config, "vision_config", None) is not None:
        config.vision_config._attn_implementation = "sdpa"

    with torch.device("meta"):
        model = cls(config)

    index_path = p / "model.safetensors.index.json"
    if index_path.exists():
        wmap = json.loads(index_path.read_text())["weight_map"]
        shard_paths = [p / fname for fname in sorted(set(wmap.values()))]
    else:
        shard_paths = [p / "model.safetensors"]

    state: dict[str, torch.Tensor] = {}
    dev_str = str(device)
    for sp in shard_paths:
        raw = load_file(str(sp), device=dev_str)
        for k in list(raw.keys()):
            t = raw.pop(k)
            if t.is_floating_point() and t.dtype != dtype:
                t = t.to(dtype)
            state[k] = t

    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    del state

    model.tie_weights()
    _materialize_nonpersistent_buffers(model, config, text_config, device)

    expected_nonpersistent = {
        name for name, _ in model.named_buffers()
        if any(tag in name for tag in ("inv_freq", "embed_scale"))
    }
    bad_missing = [k for k in missing if k not in expected_nonpersistent and not (text_config.tie_word_embeddings and k == "lm_head.weight")]
    if bad_missing:
        raise RuntimeError(f"missing weights after fast multimodal load: {bad_missing[:10]}")
    if unexpected:
        raise RuntimeError(f"unexpected weights after fast multimodal load: {unexpected[:10]}")

    for name, param in list(model.named_parameters()) + list(model.named_buffers()):
        if param.is_meta:
            raise RuntimeError(f"tensor {name} remained on meta device")

    model.eval()
    return model, config, text_config


class SlotLMHead(nn.Module):
    """Exact 256-slot FP32 output projection (~5 MB instead of 4-5.6 GiB full vocab FP32 clone)."""

    def __init__(self, weight_fp32: torch.Tensor, bias_fp32: torch.Tensor | None = None) -> None:
        super().__init__()
        self.register_buffer("weight", weight_fp32)
        if bias_fp32 is not None:
            self.register_buffer("bias", bias_fp32)
        else:
            self.bias = None

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return F.linear(hidden_states.float(), self.weight, self.bias)


class ScaledFP8Linear(nn.Module):
    """Opt-in rowwise W8A8 FP8 linear layer backed by torch._scaled_mm for Blackwell sm_121."""

    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        w = linear.weight.detach()
        assert w.ndim == 2
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        w_f = w.float()
        w_scale = (w_f.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / 448.0).to(torch.float32)
        w_q_t = (w_f / w_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).t()
        self.register_buffer("weight_q_t", w_q_t)
        self.register_buffer("weight_scale", w_scale.t().contiguous())
        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.detach().to(torch.bfloat16))
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2 = x.reshape(-1, self.in_features)
        if x2.shape[0] == 0:
            out = torch.empty((0, self.out_features), dtype=torch.bfloat16, device=x.device)
            return out.reshape(*orig_shape[:-1], self.out_features)
        x_scale = (x2.abs().amax(dim=1, keepdim=True).to(torch.float32).clamp(min=1e-12) / 448.0)
        x_q = (x2.float() / x_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        out = torch._scaled_mm(
            x_q,
            self.weight_q_t,
            scale_a=x_scale,
            scale_b=self.weight_scale,
            bias=self.bias,
            out_dtype=torch.bfloat16,
        )
        return out.reshape(*orig_shape[:-1], self.out_features)


def quantize_decoder_linears_fp8(language_model: nn.Module) -> int:
    """Replace language-decoder Linear layers (dim % 16 == 0) with ScaledFP8Linear. Keeps vision encoder,
    norms, conv1d, embeddings, and SlotLMHead in high precision.
    """
    replaced = 0
    for layer in language_model.layers:
        for _, parent in layer.named_modules():
            for child_name, child in list(parent.named_children()):
                if isinstance(child, nn.Linear) and child.in_features % 16 == 0 and child.out_features % 16 == 0:
                    setattr(parent, child_name, ScaledFP8Linear(child))
                    del child
                    replaced += 1
    torch.cuda.empty_cache()
    return replaced


def fast_fork_cache(base: DynamicCache, n: int) -> DynamicCache:
    """Fork a batch-1 DynamicCache to batch size n without copy.deepcopy."""
    new_layers = []
    for layer in base.layers:
        if isinstance(layer, DynamicSlidingWindowLayer):
            nl = DynamicSlidingWindowLayer(sliding_window=layer.sliding_window)
            nl.cumulative_length = layer.cumulative_length
            nl._sliding_window_tensor = layer._sliding_window_tensor
            nl.record_past = layer.record_past
            nl.is_initialized = layer.is_initialized
            nl.device = layer.device
            if layer.is_initialized and layer.keys is not None and layer.keys.numel() > 0:
                nl.keys = layer.keys.expand(n, -1, -1, -1).contiguous()
                nl.values = layer.values.expand(n, -1, -1, -1).contiguous()
            else:
                nl.keys = layer.keys
                nl.values = layer.values
            new_layers.append(nl)
        elif isinstance(layer, DynamicLayer):
            nl = DynamicLayer()
            nl.is_initialized = layer.is_initialized
            nl.device = getattr(layer, "device", None)
            if layer.is_initialized and layer.keys is not None and layer.keys.numel() > 0:
                nl.keys = layer.keys.expand(n, -1, -1, -1).contiguous()
                nl.values = layer.values.expand(n, -1, -1, -1).contiguous()
            else:
                nl.keys = layer.keys
                nl.values = layer.values
            new_layers.append(nl)
        elif isinstance(layer, LinearAttentionLayer):
            nl = LinearAttentionLayer(number_of_states=layer.number_of_states)
            nl.is_conv_states_initialized = dict(layer.is_conv_states_initialized)
            nl.is_recurrent_states_initialized = dict(layer.is_recurrent_states_initialized)
            nl.has_previous_state = dict(layer.has_previous_state)
            nl.conv_kernel_size = dict(layer.conv_kernel_size)
            if hasattr(layer, "cumulative_length_linear"):
                nl.cumulative_length_linear = layer.cumulative_length_linear.clone()
            nl.device = layer.device
            nl.dtype = layer.dtype
            nl.record_past = layer.record_past
            for k, v in layer.conv_states.items():
                if v is not None:
                    nl.conv_states[k] = v.expand(n, *([-1] * (v.ndim - 1))).contiguous()
            for k, v in layer.recurrent_states.items():
                if v is not None:
                    nl.recurrent_states[k] = v.expand(n, *([-1] * (v.ndim - 1))).contiguous()
            new_layers.append(nl)
        else:
            raise RuntimeError(f"unsupported cache layer type {type(layer).__name__}")
    out = DynamicCache(offloading=False)
    out.layers = new_layers
    return out


class OptimizedDecisionEngine:
    """Drop-in lossless BF16 (or opt-in FP8) multimodal DecisionEngine for elephant-1 & bison-1."""

    def __init__(
        self,
        model_path: str,
        device: str = "cuda:0",
        precision: str = "bf16",
        max_branch_tokens: int = 32768,
        max_request_tokens: int = 65536,
        fork_token_budget: int = 200_000,
        style: PromptStyle = DEFAULT_STYLE,
        prefix_cache_slots: int = 0,
        compile_mode: str = "none",
        media_root: str | Path | None = None,
        allow_local_paths: bool = True,
    ) -> None:
        t0 = time.perf_counter()
        self.model_path = model_path
        self.device = torch.device(device)
        self.precision = precision
        self.max_branch_tokens = max_branch_tokens
        self.max_request_tokens = max_request_tokens
        self.fork_token_budget = fork_token_budget
        self.style = style
        self.prefix_cache_slots = prefix_cache_slots
        self.compile_mode = compile_mode
        self.media_root = Path(media_root) if media_root is not None else None
        self.allow_local_paths = allow_local_paths
        self._prefix_cache: OrderedDict[str, tuple[DynamicCache, int]] = OrderedDict()

        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
        self.tokenizer = self.processor.tokenizer
        if getattr(self.tokenizer, "chat_template", None) is None:
            self.tokenizer.chat_template = self.processor.chat_template
        self.pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id
        self.calibration = Calibration.load(Path(model_path) / "calibration.json") if (Path(model_path) / "calibration.json").exists() else Calibration()
        self.readout_cfg = resolve_readout_config(model_path)
        self.slot_ids = self._verify_slots()

        self.model, self.config, self.text_config = fast_load_multimodal_model(model_path, self.device, dtype=torch.bfloat16)
        self.language_model = self.model.model.language_model
        self.model_type = self.text_config.model_type
        self.is_qwen = "qwen" in self.model_type
        self.template_kwargs = {"enable_thinking": False} if self.is_qwen else {}
        self.layer_types = list(self.text_config.layer_types)
        self.sliding_window = getattr(self.text_config, "sliding_window", None)
        self.final_logit_softcapping = getattr(self.text_config, "final_logit_softcapping", None)
        self.vision_ids = {
            i for i in (
                getattr(self.config, "image_token_id", None),
                getattr(self.config, "video_token_id", None),
                getattr(self.config, "vision_start_token_id", None),
                getattr(self.config, "vision_end_token_id", None),
                getattr(self.config, "boi_token_id", None),
                getattr(self.config, "eoi_token_id", None),
            ) if i is not None
        }

        if self.readout_cfg.head:
            raise NotImplementedError("learned readout head not needed for slot_lm models")
        full_head = self.model.get_output_embeddings()
        slot_w = full_head.weight.detach()[self.slot_ids].to(torch.float32).contiguous()
        slot_b = full_head.bias.detach()[self.slot_ids].to(torch.float32).contiguous() if getattr(full_head, "bias", None) is not None else None
        self.model.lm_head = SlotLMHead(slot_w, slot_b).to(self.device)
        del full_head
        if not self.text_config.tie_word_embeddings:
            torch.cuda.empty_cache()

        self.fp8_layers = 0
        if precision == "fp8":
            self.fp8_layers = quantize_decoder_linears_fp8(self.language_model)
        elif precision != "bf16":
            raise ValueError(f"unsupported precision {precision!r}; expected bf16 or fp8")

        if self.readout_cfg.noncausal:
            for lt, layer in zip(self.layer_types, self.language_model.layers):
                if lt == "full_attention":
                    layer.self_attn.is_causal = False

        if compile_mode == "mlp":
            for layer in self.language_model.layers:
                if hasattr(layer, "mlp"):
                    layer.mlp = torch.compile(layer.mlp, dynamic=True)
                for nname in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"):
                    if hasattr(layer, nname):
                        setattr(layer, nname, torch.compile(getattr(layer, nname), dynamic=True))
            self.language_model.norm = torch.compile(self.language_model.norm, dynamic=True)
        elif compile_mode == "layers":
            for i in range(len(self.language_model.layers)):
                self.language_model.layers[i] = torch.compile(self.language_model.layers[i], dynamic=True)

        self.load_s = round(time.perf_counter() - t0, 3)
        self.info = EngineInfo(
            model_path=model_path,
            model_type=self.model_type,
            dtype=precision,
            device=str(self.device),
            fork_mode="batched",
            fork_max_abs_diff=0.0,
            prompt_version=PROMPT_VERSION,
            extra={
                "attention": self.readout_cfg.attention,
                "readout": self.readout_cfg.readout,
                "fp8_layers": self.fp8_layers,
                "compile_mode": compile_mode,
                "multimodal": True,
                "calibration": self.calibration.source,
            },
        )

    def clear_prefix_cache(self) -> None:
        self._prefix_cache.clear()

    def _verify_slots(self) -> list[int]:
        def one(label):
            enc = self.tokenizer.encode(label, add_special_tokens=False)
            return enc[0] if len(enc) == 1 and self.tokenizer.decode(enc) == label else None

        ids = [one(l) for l in LETTERS]
        if any(i is None for i in ids):
            bad = [l for l, i in zip(LETTERS, ids) if i is None]
            raise ValueError(f"answer slots {bad} failed round-trip tokenization")
        extra = [one(l) for l in SLOT_LABELS[len(LETTERS):]]
        if all(i is not None for i in extra):
            ids += extra
        self.max_slots = len(ids)
        return ids

    def _render_prompt(self, state: Any, suffix: str, media: list[dict] | None = None) -> str:
        msgs = build_messages(state, suffix, self.style)
        if media:
            return mmedia.render_prompt(self.processor, self.template_kwargs, msgs, media)
        return self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **self.template_kwargs)

    def _encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def _prepare_prefix_and_suffixes(self, state: Any, rendered: list[RenderedQuestion], media_items: list[dict]):
        prompts = [self._render_prompt(state, r.suffix, media_items) for r in rendered]
        full = [self._encode(p) for p in prompts]
        prefix_text = self._render_prompt(state, MARK, media_items)
        cut = prefix_text.index(MARK)
        prefix_u = self._encode(prefix_text[:cut])
        n = len(prefix_u)
        while n > 0 and not all(ids[:n] == prefix_u[:n] for ids in full):
            n -= 1
        suffixes = [ids[n:] for ids in full]
        if any(len(s) == 0 for s in suffixes):
            raise ValueError("empty suffix")

        if not media_items:
            p_ids = prefix_u[:n]
            key = hashlib.sha256(bytes(f"txt:{p_ids}", "ascii")).hexdigest() if self.prefix_cache_slots > 0 else ""
            return p_ids, suffixes, None, key

        if any(t in self.vision_ids for s in suffixes for t in s):
            raise ValueError("media placeholders belong in state, not in questions")

        pil_images = []
        hasher = hashlib.sha256() if self.prefix_cache_slots > 0 else None
        if hasher is not None:
            hasher.update(b"mm:")
        for item in media_items:
            if item["type"] != "image":
                raise NotImplementedError("only image media items are supported")
            im = mmedia.open_image(item, root=self.media_root, allow_paths=self.allow_local_paths)
            pil_images.append(im)
            if hasher is not None:
                hasher.update(f"{im.width}x{im.height}:".encode("ascii"))
                hasher.update(im.tobytes())

        self.tokenizer.padding_side = "right"
        out = self.processor(text=[prompts[0]], images=pil_images, return_tensors="pt")
        expanded = out["input_ids"][0].tolist()
        P = n + len(expanded) - len(full[0])
        if expanded[P:] != suffixes[0]:
            raise RuntimeError("expanded prompt does not end with branch suffix; vision block outside prefix")

        inputs: dict[str, torch.Tensor] = {
            "input_ids": out["input_ids"][:, :P],
            "attention_mask": out["attention_mask"][:, :P],
        }
        for k in ("mm_token_type_ids", "pixel_values", "image_grid_thw", "image_position_ids"):
            if k in out and out[k] is not None:
                v = out[k]
                inputs[k] = v[:, :P] if k == "mm_token_type_ids" else v
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        p_ids = expanded[:P]
        if hasher is not None:
            hasher.update(bytes(str(p_ids), "ascii"))
            key = hasher.hexdigest()
        else:
            key = ""
        return p_ids, suffixes, inputs, key

    def _plan_chunks(self, q: ChoiceQuestion) -> list[list[str]]:
        names = list(q.criteria.keys())
        n_chunks = -(-len(names) // (self.max_slots - 1))
        size = -(-len(names) // n_chunks)
        return [names[i:i + size] for i in range(0, len(names), size)]

    def _prefill_text_masks(self, embeds: torch.Tensor, cache: DynamicCache, P: int) -> dict[str, torch.Tensor | None]:
        pos = torch.arange(P, device=self.device).unsqueeze(0)
        if self.is_qwen:
            return {"full_attention": None, "linear_attention": None}
        if self.sliding_window and P > self.sliding_window:
            sw_mask = create_sliding_window_causal_mask(
                config=self.text_config, inputs_embeds=embeds, attention_mask=None, cache=cache, position_ids=pos
            )
        else:
            sw_mask = None
        return {"full_attention": None, "sliding_attention": sw_mask}

    def _suffix_masks(self, B: int, P: int, sufs: list[list[int]], cache: DynamicCache, pos: torch.Tensor) -> dict[str, torch.Tensor | None]:
        width = max(len(s) for s in sufs)
        uniform_len = all(len(s) == width for s in sufs)
        dummy = torch.empty((B, width, 1), dtype=torch.bfloat16, device=self.device)

        if uniform_len and self.readout_cfg.noncausal:
            full_mask = None
        else:
            pad_2d = torch.zeros((B, P + width), dtype=torch.long, device=self.device)
            for r, s in enumerate(sufs):
                pad_2d[r, : P + len(s)] = 1
            bids = ro.block_ids([P] * B, [P + len(s) for s in sufs], P + width, self.device) if self.readout_cfg.noncausal else None
            full_mask = create_causal_mask(
                config=self.text_config,
                inputs_embeds=dummy,
                attention_mask=pad_2d,
                cache=cache,
                position_ids=pos,
                block_sequence_ids=bids,
            )

        if self.is_qwen:
            if uniform_len:
                lin_mask = None
            else:
                lin_mask = torch.zeros((B, width), dtype=torch.long, device=self.device)
                for r, s in enumerate(sufs):
                    lin_mask[r, : len(s)] = 1
                if lin_mask.all():
                    lin_mask = None
            return {"full_attention": full_mask, "linear_attention": lin_mask}

        pad_2d = torch.zeros((B, P + width), dtype=torch.long, device=self.device)
        for r, s in enumerate(sufs):
            pad_2d[r, : P + len(s)] = 1
        sw_mask = create_sliding_window_causal_mask(
            config=self.text_config,
            inputs_embeds=dummy,
            attention_mask=pad_2d if not uniform_len else None,
            cache=cache,
            position_ids=pos,
        )
        return {"full_attention": full_mask, "sliding_attention": sw_mask}

    def _get_or_prefill_prefix(self, prefix_ids: list[int], mm_inputs: dict[str, torch.Tensor] | None, cache_key: str) -> tuple[DynamicCache, int, bool]:
        if cache_key and cache_key in self._prefix_cache:
            self._prefix_cache.move_to_end(cache_key)
            base, delta = self._prefix_cache[cache_key]
            return base, delta, True

        P = len(prefix_ids)
        cache = DynamicCache(config=self.text_config)
        dummy = torch.empty((1, P, 1), dtype=torch.bfloat16, device=self.device)

        if mm_inputs is None:
            ids_t = torch.tensor([prefix_ids], dtype=torch.long, device=self.device)
            mask_map = self._prefill_text_masks(dummy, cache, P)
            out = self.language_model(input_ids=ids_t, attention_mask=mask_map, cache=cache, use_cache=True, return_dict=True)
            base = out.cache if hasattr(out, "cache") and out.cache is not None else out.past_key_values
            delta = 0
            del out
        elif self.is_qwen:
            mm_model = self.model.model
            positions, deltas = mm_model.get_rope_index(
                mm_inputs["input_ids"],
                mm_token_type_ids=mm_inputs["mm_token_type_ids"],
                attention_mask=mm_inputs["attention_mask"],
                image_grid_thw=mm_inputs.get("image_grid_thw"),
            )
            delta = int(deltas.view(-1)[0])
            text_pos = torch.arange(P, device=self.device).view(1, 1, -1)
            pos_4 = torch.cat([text_pos, positions.to(self.device)], dim=0)

            emb = self.language_model.get_input_embeddings()(mm_inputs["input_ids"])
            feats = torch.cat(
                mm_model.get_image_features(mm_inputs["pixel_values"], mm_inputs["image_grid_thw"], return_dict=True).pooler_output,
                dim=0,
            ).to(emb.device, emb.dtype)
            img_mask, _ = mm_model.get_placeholder_mask(mm_inputs["input_ids"], inputs_embeds=emb, image_features=feats)
            emb = emb.masked_scatter(img_mask, feats)

            out = self.language_model(
                inputs_embeds=emb,
                position_ids=pos_4,
                attention_mask={"full_attention": None, "linear_attention": None},
                cache=cache,
                use_cache=True,
                return_dict=True,
            )
            base = out.cache if hasattr(out, "cache") and out.cache is not None else out.past_key_values
            del out, emb, feats
        else:
            # Gemma4 multimodal Pass 1: preserve sliding vision blockwise mask while full_attention stays unmasked FlashAttention
            pos = torch.arange(P, device=self.device).unsqueeze(0)
            bids = get_block_sequence_ids_for_mask(mm_inputs["mm_token_type_ids"], device=self.device)
            vis_masks = create_masks_for_vision_model(
                config=self.text_config,
                inputs_embeds=dummy,
                attention_mask=mm_inputs["attention_mask"],
                cache=cache,
                position_ids=pos,
                block_sequence_ids=bids,
            )
            mask_map = {
                "full_attention": None if self.readout_cfg.noncausal else vis_masks["full_attention"],
                "sliding_attention": vis_masks["sliding_attention"],
            }
            out = self.model.model(
                input_ids=mm_inputs["input_ids"],
                pixel_values=mm_inputs["pixel_values"],
                image_position_ids=mm_inputs["image_position_ids"],
                mm_token_type_ids=mm_inputs["mm_token_type_ids"],
                attention_mask=mask_map,
                position_ids=pos,
                cache=cache,
                use_cache=True,
                return_dict=True,
            )
            base = out.cache if hasattr(out, "cache") and out.cache is not None else out.past_key_values
            delta = 0
            del out

        if cache_key:
            self._prefix_cache[cache_key] = (base, delta)
            while len(self._prefix_cache) > self.prefix_cache_slots:
                self._prefix_cache.popitem(last=False)
        return base, delta, False

    def _run_batched(self, rendered: list[RenderedQuestion], prefix_ids: list[int], suffixes: list[list[int]], mm_inputs, cache_key: str):
        P = len(prefix_ids)
        chunk = max(1, min(len(rendered), self.fork_token_budget // max(P, 1)))
        results: list[BranchResult | None] = [None] * len(rendered)

        with torch.inference_mode():
            base, delta, cache_hit = self._get_or_prefill_prefix(prefix_ids, mm_inputs, cache_key)
            start = 0
            while start < len(rendered):
                idx = list(range(start, min(start + chunk, len(rendered))))
                try:
                    self._run_chunk(base, P, delta, idx, rendered, suffixes, results)
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if chunk == 1:
                        raise
                    chunk = max(1, chunk // 2)
                    continue
                start += len(idx)
            if not cache_key:
                del base
        return results, cache_hit

    def _run_chunk(self, base: DynamicCache, P: int, delta: int, idx: list[int], rendered, suffixes, results) -> None:
        sufs = [suffixes[i] for i in idx]
        B = len(idx)
        width = max(len(s) for s in sufs)
        ids = torch.full((B, width), self.pad_id, dtype=torch.long, device=self.device)
        pos = torch.zeros((B, width), dtype=torch.long, device=self.device)
        ends = []
        for row, s in enumerate(sufs):
            L = len(s)
            ids[row, :L] = torch.tensor(s, dtype=torch.long, device=self.device)
            pos[row, :L] = torch.arange(P, P + L, dtype=torch.long, device=self.device) + delta
            ends.append(L - 1)
        keep = sorted(set(ends))
        keep_t = torch.tensor(keep, dtype=torch.long, device=self.device)

        cache = fast_fork_cache(base, B)
        pos_in = pos[None, ...].expand(4, B, width) if self.is_qwen else pos
        mask_map = self._suffix_masks(B, P, sufs, cache, pos)
        try:
            o = self.language_model(
                input_ids=ids,
                attention_mask=mask_map,
                position_ids=pos_in,
                cache=cache,
                use_cache=True,
                return_dict=True,
            )
            hidden_kept = o.last_hidden_state[:, keep_t, :]
            logits = self.model.lm_head(hidden_kept)
            if self.final_logit_softcapping is not None:
                logits = torch.tanh(logits / self.final_logit_softcapping) * self.final_logit_softcapping

            for row, i in enumerate(idx):
                r = rendered[i]
                lpos = keep.index(ends[row])
                sel = logits[row, lpos, : r.n_slots].tolist()
                results[i] = BranchResult(r.qid, r.kind, r.labels, r.descriptions, sel, 1.0, len(sufs[row]))
            del o, hidden_kept, logits
        finally:
            del cache

    def decide(
        self,
        request: SystemOneRequest,
        debias: int = 1,
        debug: bool = False,
        media: list[dict[str, Any]] | None = None,
    ) -> tuple[SystemOneResponse, dict[str, Any]]:
        t0 = time.perf_counter()
        raw_media = media if media is not None else getattr(request, "media", None)
        media_items = mmedia.check_items(raw_media)

        rendered: list[RenderedQuestion] = []
        owners: list[tuple[str, list[int], int | None]] = []
        for qid, q in request.questions.items():
            if isinstance(q, ChoiceQuestion) and len(q.criteria) > self.max_slots:
                for ci, names in enumerate(self._plan_chunks(q)):
                    sub = ChoiceQuestion(
                        type="choice",
                        instructions=q.instructions,
                        criteria={**{n: q.criteria[n] for n in names}, NONE_OPTION: NONE_DESCRIPTION},
                    )
                    rendered.append(render_question(qid, sub, style=self.style))
                    owners.append((qid, list(range(len(names) + 1)), ci))
                continue
            base_q = render_question(qid, q, style=self.style)
            k = base_q.n_slots
            shifts = range(min(max(debias, 1), k)) if k > 1 else range(1)
            for s in shifts:
                order = [(i + s) % k for i in range(k)]
                rendered.append(render_question(qid, q, order=order if s else None, style=self.style))
                owners.append((qid, order, None))

        prefix_ids, suffixes, mm_inputs, cache_key = self._prepare_prefix_and_suffixes(request.state, rendered, media_items)
        longest = len(prefix_ids) + max(len(s) for s in suffixes)
        total = len(prefix_ids) + sum(len(s) for s in suffixes)
        if longest > self.max_branch_tokens:
            raise ValueError(f"branch tokens {longest} > {self.max_branch_tokens}")
        if total > self.max_request_tokens:
            raise ValueError(f"total tokens {total} > {self.max_request_tokens}")

        t1 = time.perf_counter()
        branches, cache_hit = self._run_batched(rendered, prefix_ids, suffixes, mm_inputs, cache_key)
        t2 = time.perf_counter()

        acc: dict[str, dict[str, Any]] = {}
        chunked: dict[str, dict[str, Any]] = {}
        for br, (qid, order, ci) in zip(branches, owners):
            temp = self.calibration.temperature(br.kind, len(br.labels))
            probs = softmax(br.logits, temp)
            if ci is not None:
                c = chunked.setdefault(qid, {"scores": {}, "weights": [], "mass": 0.0, "n": 0, "logits": []})
                none_p = probs[br.labels.index(NONE_OPTION)]
                keep_w = max(1.0 - none_p, 1e-9)
                for lab, p in zip(br.labels, probs):
                    if lab != NONE_OPTION:
                        c["scores"][lab] = (p / keep_w, keep_w)
                c["weights"].append(keep_w)
                c["mass"] += br.allowed_mass
                c["n"] += 1
                c["logits"].append(br.logits)
                continue
            slot = acc.setdefault(qid, {"kind": br.kind, "probs": None, "labels": None, "descriptions": None, "n": 0, "mass": 0.0, "logits": []})
            if slot["probs"] is None:
                k = len(br.labels)
                slot["probs"] = [0.0] * k
                slot["labels"] = [None] * k
                slot["descriptions"] = [None] * k
            for pos_i, orig_i in enumerate(order):
                slot["probs"][orig_i] += probs[pos_i]
                slot["labels"][orig_i] = br.labels[pos_i]
                slot["descriptions"][orig_i] = br.descriptions[pos_i]
            slot["n"] += 1
            slot["mass"] += br.allowed_mass
            slot["logits"].append(br.logits)

        answers: dict[str, Answer] = {}
        diag: dict[str, Any] = {}
        for qid, c in chunked.items():
            total_w = sum(c["weights"]) or 1.0
            names = list(request.questions[qid].criteria.keys())
            probs = [c["scores"][n][0] * (c["scores"][n][1] / total_w) for n in names]
            answers[qid] = make_choice(names, probs)
            diag[qid] = {"allowed_token_mass": 1.0, "slot_logits": c["logits"], "chunks": c["n"]}
        for qid, slot in acc.items():
            probs = [p / slot["n"] for p in slot["probs"]]
            if slot["kind"] == "noul":
                answers[qid] = make_noul(probs[0])
            elif slot["kind"] == "choice":
                answers[qid] = make_choice(slot["labels"], probs)
            else:
                answers[qid] = make_score(slot["descriptions"], probs)
            diag[qid] = {"allowed_token_mass": 1.0, "slot_logits": slot["logits"]}

        response = SystemOneResponse(model="", answers=answers, usage=Usage(input_tokens=total, output_tokens=len(request.questions)))
        meta = {
            "prompt_version": self.style.name,
            "prefix_tokens": len(prefix_ids),
            "branches": len(rendered),
            "prefix_cache_hit": cache_hit,
            "media_images": len(media_items),
            "timing": {"render_s": t1 - t0, "forward_s": t2 - t1, "total_s": time.perf_counter() - t0},
        }
        if debug:
            meta["diagnostics"] = diag
        return response, meta
