"""vlminfer.py - Phase 3 VLM A 13 (registry v1.3 14.6 / 14.18 item 7, <= 4B), first-pass check S-infer.

    python p3/vlminfer.py --model moondream2
Input (registry 14.6 'visual QA / spatial relation'): 100 synthetic Sort-of-CLEVR scenes (6 coloured objects,
circle or square, 224 px) drawn here with fixed seed, two questions each:
  shape     "What is the shape of the red object? Answer with one word: circle or square."     chance 1/2
  relation  "Which colour is the object closest to the red object? ... one word from: ..."     chance 1/5
Metric: accuracy over the 200 answers (first option word found in the reply). Pass: the first 5 questions asked
twice give the same reply (greedy decoding) and accuracy > chance (0.35). VideoLLaMA3 and SpatialBot get the
same still images (registry 14.6: video and spatial inputs are not needed for the S check).
Models run in two separate envs (no existing env touched): latest transformers = <data_root>/envs/p3_pub
(Qwen2.5-VL, Gemma 4, R1-VL); transformers 4.51 = <data_root>/envs/p3_vlm (remote-code models).
HF downloads go to the dedicated cache HF_HOME=<data_root>/cache/hf_p3vlm (deleted after Phase 3).
Any download / install / API failure -> blocked with the reason; the queue continues.
"""
import argparse
import contextlib
import io
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p3common import ROOT, finish, make_run  # noqa: E402

EXT = ROOT / "ext"
COLORS = {"red": (220, 30, 30), "green": (30, 170, 60), "blue": (40, 70, 220), "yellow": (240, 210, 20),
          "orange": (245, 130, 20), "purple": (140, 50, 170)}
# name: (kind, candidate HF ids, search term, code repository, note)
MODELS = {
    "qwen25vl": ("itt", ["Qwen/Qwen2.5-VL-3B-Instruct"], "Qwen2.5-VL-3B-Instruct", None, "Qwen2.5-VL 3B (Bai et al. 2025)"),
    "gemma4": ("itt", ["google/gemma-4-E2B-it"], "gemma-4-E2B-it", None, "Gemma 4 E2B instruction-tuned (Google 2026)"),
    "r1vl": ("itt", ["jingyi0000/R1-VL-2B"], "R1-VL-2B", None, "R1-VL 2B (Zhang et al. 2025, StepGRPO on Qwen2-VL)"),
    "moondream2": ("moondream", ["vikhyatk/moondream2"], "moondream2", None, "Moondream2 (vikhyatk)"),
    "tinyllava": ("tinyllava", ["tinyllava/TinyLLaVA-Phi-2-SigLIP-3.1B"], "TinyLLaVA", None,
                  "TinyLLaVA Phi-2 SigLIP 3.1B (Zhou et al. 2024)"),
    "fastvlm": ("llava", ["apple/FastVLM-0.5B"], "FastVLM", None, "FastVLM 0.5B (Vasu et al. 2025)"),
    "bunny": ("llava", ["BAAI/Bunny-v1_1-4B", "BAAI/Bunny-v1_0-3B"], "Bunny", None, "Bunny (He et al. 2024)"),
    "nanollava": ("llava", ["qnguyen3/nanoLLaVA-1.5", "qnguyen3/nanoLLaVA"], "nanoLLaVA", None, "nanoLLaVA"),
    "spatialbot": ("llava", ["RussRobin/SpatialBot-3B"], "SpatialBot", None, "SpatialBot 3B (Cai et al. 2025), RGB only"),
    "videollama3": ("videollama3", ["DAMO-NLP-SG/VideoLLaMA3-2B"], "VideoLLaMA3-2B", None,
                    "VideoLLaMA3 2B (Zhang et al. 2025), still images"),
    "deepseek_vl2": ("deepseek_vl2", ["deepseek-ai/deepseek-vl2-tiny"], "deepseek-vl2-tiny",
                     "https://github.com/deepseek-ai/DeepSeek-VL2", "DeepSeek-VL2 tiny (Wu et al. 2024)"),
    "mobilevlm_v2": ("mobilevlm", ["mtgv/MobileVLM_V2-1.7B"], "MobileVLM_V2",
                     "https://github.com/Meituan-AutoML/MobileVLM", "MobileVLM V2 1.7B (Chu et al. 2024)"),
    "qwen2vl": ("itt", ["Qwen/Qwen2-VL-2B-Instruct"], "Qwen2-VL-2B-Instruct", None, "Qwen2-VL 2B (Wang et al. 2024)"),
    "kosmos2": ("kosmos", ["microsoft/kosmos-2-patch14-224"], "kosmos-2", None, "Kosmos-2 (Peng et al. 2023)"),
    "visual_rft": ("itt", ["Zery/Qwen2-VL-2B_visual_rft_lisa_IoU_reward"], "visual_rft", None,
                   "Visual-RFT (Liu et al. 2025), Qwen2-VL 2B RFT checkpoint"),
    "mobilevlm": ("mobilevlm", ["mtgv/MobileVLM-1.7B"], "MobileVLM-1.7B", "https://github.com/Meituan-AutoML/MobileVLM",
                  "MobileVLM 1.7B (Chu et al. 2023)"),
    # ---- Phase 4 VLM (registry 14.17: 7-11B, <= 24 GB, one per GPU); run names vlm_p4_*, not built by build_p3
    "p4_llava15": ("itt", ["llava-hf/llava-1.5-7b-hf"], "llava-1.5-7b-hf", None, "LLaVA-1.5 7B (Liu et al. 2024)"),
    "p4_llava_next": ("itt", ["llava-hf/llava-v1.6-mistral-7b-hf"], "llava-v1.6-mistral-7b-hf", None,
                      "LLaVA-NeXT Mistral 7B (Liu et al. 2024)"),
    "p4_idefics2": ("itt", ["HuggingFaceM4/idefics2-8b"], "idefics2-8b", None, "Idefics2 8B (Laurencon et al. 2024)"),
    "p4_idefics3": ("itt", ["HuggingFaceM4/Idefics3-8B-Llama3"], "Idefics3-8B", None, "Idefics3 8B (Laurencon et al. 2024)"),
    "p4_phi4mm": ("itt", ["microsoft/Phi-4-multimodal-instruct"], "Phi-4-multimodal-instruct", None,
                  "Phi-4-Multimodal 5.6B (Microsoft 2025)"),
    "p4_video_llava": ("itt", ["LanguageBind/Video-LLaVA-7B-hf"], "Video-LLaVA-7B-hf", None,
                       "Video-LLaVA 7B (Lin et al. 2024), still images"),
    "p4_llava_cot": ("itt", ["Xkev/Llama-3.2V-11B-cot"], "Llama-3.2V-11B-cot", None, "LLaVA-CoT 11B (Xu et al. 2024)"),
    "p4_vision_r1": ("itt", ["Osilly/Vision-R1-7B"], "Vision-R1-7B", None, "Vision-R1 7B (Huang et al. 2025)"),
    "p4_mm_eureka": ("itt", ["FanqingM/MM-Eureka-Qwen-7B"], "MM-Eureka-Qwen-7B", None, "MM-Eureka 7B (Meng et al. 2025)"),
    "p4_openvlthinker": ("itt", ["ydeng9/OpenVLThinker-7B"], "OpenVLThinker-7B", None, "OpenVLThinker 7B (Deng et al. 2025)"),
    "p4_r1_onevision": ("itt", ["Fancy-MLLM/R1-Onevision-7B"], "R1-Onevision-7B", None, "R1-Onevision 7B (Yang et al. 2025)"),
    "p4_mulberry": ("itt", ["HuanjinYao/Mulberry_qwen2vl_7b"], "Mulberry_qwen2vl_7b", None, "Mulberry 7B (Yao et al. 2024)"),
    "p4_instructblip": ("plain", ["Salesforce/instructblip-vicuna-7b"], "instructblip-vicuna-7b", None,
                        "InstructBLIP Vicuna 7B (Dai et al. 2023)"),
    # ---- Phase 3 VLM B (12-31)
    "instructblip": ("plain", ["Salesforce/instructblip-flan-t5-xl"], "instructblip-flan-t5-xl", None,
                     "InstructBLIP Flan-T5-XL 4B (Dai et al. 2023)"),
    "janus_pro": ("itt", ["deepseek-community/Janus-Pro-1B"], "Janus-Pro-1B", None,
                  "Janus-Pro 1B (Chen et al. 2025), transformers port"),
    "janus": ("janus", ["deepseek-ai/Janus-1.3B"], "Janus-1.3B", "https://github.com/deepseek-ai/Janus",
              "Janus 1.3B (Wu et al. 2024), authors' janus package"),
    "qwen25_omni": ("omni", ["Qwen/Qwen2.5-Omni-3B"], "Qwen2.5-Omni-3B", None,
                    "Qwen2.5-Omni 3B (Xu et al. 2025), thinker only (text output)"),
    "deepseek_vl": ("deepseek_vl", ["deepseek-ai/deepseek-vl-1.3b-chat"], "deepseek-vl-1.3b-chat",
                    "https://github.com/deepseek-ai/DeepSeek-VL", "DeepSeek-VL 1.3B chat (Lu et al. 2024)"),
    "coca": ("coca", ["laion/CoCa-ViT-B-32-laion2B-s13B-b90k"], "CoCa-ViT-B-32", None,
             "CoCa ViT-B/32 LAION-2B (Yu et al. 2022), OpenCLIP; answers by contrastive scoring of option sentences"),
    "openflamingo": ("openflamingo", ["openflamingo/OpenFlamingo-3B-vitl-mpt1b"], "OpenFlamingo-3B", None,
                     "OpenFlamingo 3B (Awadalla et al. 2023), zero-shot"),
    # document / OCR models: synthetic word images (see OCR below)
    "got_ocr2": ("got", ["stepfun-ai/GOT-OCR-2.0-hf"], "GOT-OCR-2.0-hf", None, "GOT-OCR 2.0 (Wei et al. 2024)"),
    "donut": ("donut", ["naver-clova-ix/donut-base"], "donut-base", None,
              "Donut base (Kim et al. 2022), SynthDoG reading task"),
    "deepseek_ocr": ("deepseek_ocr", ["deepseek-ai/DeepSeek-OCR"], "DeepSeek-OCR", None,
                     "DeepSeek-OCR (Wei et al. 2025), eager attention"),
    "deepseek_ocr2": ("deepseek_ocr", ["deepseek-ai/DeepSeek-OCR-2"], "DeepSeek-OCR-2", None,
                      "DeepSeek-OCR 2 (2026), eager attention"),
    "roborefer": ("none", ["Zhoues/RoboRefer-2B-SFT"], "RoboRefer", "https://github.com/Zhoues/RoboRefer",
                  "RoboRefer 2B (Zhou et al. 2025)"),
}
MAXTOK = int(os.environ.get("VLM_MAXTOK", "16"))      # reasoning models: 512, answer after </think>
BUNNY_SYS = ("A chat between a curious user and an artificial intelligence assistant. The assistant gives helpful, "
             "detailed, and polite answers to the user's questions.")


def scenes(n=100, size=224, seed=777):
    from PIL import Image, ImageDraw
    rng = np.random.default_rng(seed)
    names = list(COLORS)
    out = []
    for _ in range(n):
        img = Image.new("RGB", (size, size), (255, 255, 255))
        dr = ImageDraw.Draw(img)
        pos = []
        while len(pos) < 6:
            p = rng.uniform(24, size - 24, 2)
            if all(np.hypot(*(p - q)) > 44 for q in pos):
                pos.append(p)
        shapes = rng.choice(["circle", "square"], 6)
        for c, p, s in zip(names, pos, shapes):
            box = [p[0] - 14, p[1] - 14, p[0] + 14, p[1] + 14]
            (dr.ellipse if s == "circle" else dr.rectangle)(box, fill=COLORS[c])
        i = int(rng.integers(6))
        d = [np.hypot(*(pos[i] - pos[j])) if j != i else 1e9 for j in range(6)]
        near = names[int(np.argmin(d))]
        q1 = (f"What is the shape of the {names[i]} object? Answer with one word: circle or square.",
              ["circle", "square"], shapes[i])
        q2 = (f"Which color is the object closest to the {names[i]} object? Answer with one word from: "
              + ", ".join(n_ for n_ in names if n_ != names[i]) + ".", [n_ for n_ in names if n_ != names[i]], near)
        out.append((img, [q1, q2]))
    return out


OCR = ("got_ocr2", "donut", "deepseek_ocr", "deepseek_ocr2")


def word_scenes(n=100, seed=777):
    """synthetic OCR input: one random 6-letter lower-case word, black on white, 384 x 128."""
    from PIL import Image, ImageDraw, ImageFont
    rng = np.random.default_rng(seed)
    try:
        font = ImageFont.load_default(size=56)
    except TypeError:
        font = ImageFont.load_default()
    out = []
    for _ in range(n):
        w = "".join(rng.choice(list("abcdefghijkmnoprstuvwxyz"), 6))
        img = Image.new("RGB", (384, 128), (255, 255, 255))
        ImageDraw.Draw(img).text((30, 30), w, fill=(0, 0, 0), font=font)
        out.append((img, w))
    return out


def opts_of(q):
    if "circle or square" in q:
        return ["circle", "square"]
    return [o.strip(" .") for o in q.split("from:")[1].split(",")]


def pick(reply, options):
    r = reply.split("</think>")[-1].lower()
    hits = [(r.find(o), o) for o in options if o in r]
    return min(hits)[1] if hits else None


def resolve(cands, term):
    from huggingface_hub import HfApi
    api = HfApi()
    for c in cands:
        try:
            api.model_info(c)
            return c
        except Exception:
            continue
    found = [m.id for m in api.list_models(search=term, sort="downloads", limit=5)]
    if not found:
        raise RuntimeError(f"no HF model for {cands} / search '{term}'")
    return found[0]


def clone(url, name):
    name = {"mobilevlm": "mobilevlm_v2"}.get(name, name)            # one checkout of the MobileVLM repository
    d = EXT / name
    if not d.exists():
        EXT.mkdir(exist_ok=True)
        r = subprocess.run(["git", "clone", "-q", "--depth", "1", url, str(d)], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"git clone: {r.stderr.strip()[-150:]}")
    sys.path.insert(0, str(d))
    return d


def tail_ids(out, n):
    """generate() returns prompt + new tokens, or only new tokens when it ran on embeddings."""
    return out[n:] if out.shape[0] > n else out


def build(kind, mid, dev, repo_dir):
    """returns answer(img, question) -> str"""
    import transformers as T
    from transformers.cache_utils import DynamicCache
    if not hasattr(DynamicCache, "get_max_length"):      # removed in newer transformers, used by remote code
        DynamicCache.get_max_length = lambda self: None
    import transformers.dynamic_module_utils as dmu       # remote code that imports flash_attn: optional here
    _gi = dmu.get_imports
    dmu.get_imports = lambda f: [i for i in _gi(f) if i != "flash_attn"]
    dt = torch.bfloat16
    tmp = Path(tempfile.mkdtemp())

    def path_of(img):
        p = tmp / "q.png"
        img.save(p)
        return str(p)

    if kind == "itt":
        AM = getattr(T, "AutoModelForMultimodalLM", None) or T.AutoModelForImageTextToText
        proc = T.AutoProcessor.from_pretrained(mid)
        try:
            model = AM.from_pretrained(mid, dtype=dt)
        except TypeError:
            model = AM.from_pretrained(mid, torch_dtype=dt)
        model = model.to(dev).eval()

        def ans(img, q):
            msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": q}]}]
            inp = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                           return_tensors="pt").to(dev)
            out = model.generate(**inp, max_new_tokens=MAXTOK, do_sample=False)
            return proc.decode(out[0, inp["input_ids"].shape[1]:], skip_special_tokens=True)
        return ans
    if kind == "plain":
        proc = T.AutoProcessor.from_pretrained(mid)
        model = T.AutoModelForImageTextToText.from_pretrained(mid, torch_dtype=dt).to(dev).eval()

        def ans(img, q):
            inp = proc(images=img, text=q, return_tensors="pt").to(dev)
            inp["pixel_values"] = inp["pixel_values"].to(dt)
            out = model.generate(**inp, max_new_tokens=MAXTOK, do_sample=False)[0]
            return proc.decode(tail_ids(out, inp["input_ids"].shape[1]), skip_special_tokens=True)
        return ans
    if kind == "kosmos":
        proc = T.AutoProcessor.from_pretrained(mid)
        model = T.AutoModelForImageTextToText.from_pretrained(mid, torch_dtype=dt).to(dev).eval()

        def ans(img, q):
            inp = proc(text=f"<grounding> Question: {q} Answer:", images=img, return_tensors="pt").to(dev)
            inp["pixel_values"] = inp["pixel_values"].to(dt)
            out = model.generate(**inp, max_new_tokens=MAXTOK, do_sample=False)
            return proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        return ans
    if kind == "moondream":
        model = T.AutoModelForCausalLM.from_pretrained(mid, trust_remote_code=True, torch_dtype=dt).to(dev).eval()
        tok = None if hasattr(model, "query") else T.AutoTokenizer.from_pretrained(mid)

        def ans(img, q):
            if tok is None:
                r = model.query(img, q)
                return r["answer"] if isinstance(r, dict) else str(r)
            return model.answer_question(model.encode_image(img), q, tok)
        return ans
    if kind == "tinyllava":
        model = T.AutoModelForCausalLM.from_pretrained(mid, trust_remote_code=True, torch_dtype=torch.float16).to(dev)
        tok = T.AutoTokenizer.from_pretrained(mid, use_fast=False, model_max_length=model.config.tokenizer_model_max_length,
                                              padding_side=model.config.tokenizer_padding_side)
        model.eval()

        def ans(img, q):
            r = model.chat(prompt=q, image=path_of(img), tokenizer=tok)
            return r[0] if isinstance(r, (tuple, list)) else str(r)
        return ans
    if kind == "llava":
        tok = T.AutoTokenizer.from_pretrained(mid, trust_remote_code=True)
        if "nanoLLaVA" in mid:                       # 12-31: parts built on the CPU at load -> place by device_map
            model = T.AutoModelForCausalLM.from_pretrained(mid, trust_remote_code=True, torch_dtype=torch.float16,
                                                           device_map={"": 0}).eval()
        else:
            model = T.AutoModelForCausalLM.from_pretrained(mid, trust_remote_code=True, torch_dtype=torch.float16)
            model = model.to(dev).eval()
        vt = getattr(model, "get_vision_tower", None)          # vision tower may be built lazily on the CPU
        if vt is not None and vt() is not None:
            vt().to(dev, dtype=model.dtype)
        use_tpl = bool(getattr(tok, "chat_template", None)) and "Bunny" not in mid and "SpatialBot" not in mid

        def ans(img, q):
            if use_tpl:
                text = tok.apply_chat_template([{"role": "user", "content": f"<image>\n{q}"}], tokenize=False,
                                               add_generation_prompt=True)
            else:
                text = f"{BUNNY_SYS} USER: <image>\n{q} ASSISTANT:"
            pre, post = text.split("<image>", 1)
            a = tok(pre, add_special_tokens=not use_tpl).input_ids
            b = tok(post, add_special_tokens=False).input_ids
            ids = torch.tensor([a + [-200] + b], device=dev)
            if hasattr(model, "process_images"):
                px = model.process_images([img], model.config)
            else:
                px = model.get_vision_tower().image_processor(images=img, return_tensors="pt")["pixel_values"]
            px = px.to(dev, dtype=model.dtype)
            out = model.generate(ids, attention_mask=torch.ones_like(ids), images=px, max_new_tokens=MAXTOK,
                                 do_sample=False, use_cache=True)[0]
            return tok.decode(tail_ids(out, ids.shape[1]), skip_special_tokens=True)
        return ans
    if kind == "videollama3":
        proc = T.AutoProcessor.from_pretrained(mid, trust_remote_code=True)
        model = T.AutoModelForCausalLM.from_pretrained(mid, trust_remote_code=True, torch_dtype=dt,
                                                       attn_implementation="sdpa").to(dev).eval()

        def ans(img, q):
            conv = [{"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": [{"type": "image", "image": {"image_path": path_of(img)}},
                                                 {"type": "text", "text": q}]}]
            inp = proc(conversation=conv, add_system_prompt=True, add_generation_prompt=True, return_tensors="pt")
            inp = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in inp.items()}
            if "pixel_values" in inp:
                inp["pixel_values"] = inp["pixel_values"].to(dt)
            out = model.generate(**inp, max_new_tokens=MAXTOK, do_sample=False)[0]
            return proc.tokenizer.decode(tail_ids(out, inp["input_ids"].shape[1]), skip_special_tokens=True)
        return ans
    if kind == "deepseek_vl2":
        from deepseek_vl2.models import DeepseekVLV2Processor
        proc = DeepseekVLV2Processor.from_pretrained(mid)
        tok = proc.tokenizer
        model = T.AutoModelForCausalLM.from_pretrained(mid, trust_remote_code=True).to(dt).to(dev).eval()

        def ans(img, q):
            conv = [{"role": "<|User|>", "content": "<image>\n" + q, "images": ["x"]},
                    {"role": "<|Assistant|>", "content": ""}]
            p = proc(conversations=conv, images=[img], force_batchify=True, system_prompt="").to(dev)
            emb = model.prepare_inputs_embeds(**p)
            out = model.language.generate(inputs_embeds=emb, attention_mask=p.attention_mask,
                                          pad_token_id=tok.eos_token_id, bos_token_id=tok.bos_token_id,
                                          eos_token_id=tok.eos_token_id, max_new_tokens=MAXTOK, do_sample=False,
                                          use_cache=True)
            return tok.decode(out[0].cpu().tolist(), skip_special_tokens=True)
        return ans
    if kind == "mobilevlm":
        os.chdir(repo_dir)
        import importlib.util as ilu                    # a ROS 'scripts' package on the server shadows repo/scripts
        spec = ilu.spec_from_file_location("mobilevlm_inference", Path(repo_dir) / "scripts" / "inference.py")
        mod = ilu.module_from_spec(spec)
        spec.loader.exec_module(mod)
        inference_once = mod.inference_once

        def ans(img, q):
            args = type("Args", (), {"model_path": mid, "image_file": path_of(img), "prompt": q, "conv_mode": "v1",
                                     "temperature": 0, "top_p": None, "num_beams": 1, "max_new_tokens": MAXTOK,
                                     "load_8bit": False, "load_4bit": False})()
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                r = inference_once(args)
            return r if isinstance(r, str) else buf.getvalue().strip().splitlines()[-1]
        return ans
    if kind == "omni":
        proc = T.Qwen2_5OmniProcessor.from_pretrained(mid)
        model = T.Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(mid, torch_dtype=dt).to(dev).eval()

        def ans(img, q):
            msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": q}]}]
            text = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
            inp = proc(text=text, images=[img], return_tensors="pt", padding=True).to(dev)
            out = model.generate(**inp, max_new_tokens=MAXTOK, do_sample=False)
            return proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        return ans
    if kind == "janus":
        from janus.models import MultiModalityCausalLM, VLChatProcessor
        proc = VLChatProcessor.from_pretrained(mid)
        tok = proc.tokenizer
        cfg = T.AutoConfig.from_pretrained(mid, trust_remote_code=True)
        for sub in ("language_config", "vision_config"):              # 12-31: no flash-attn on the server
            c_ = getattr(cfg, sub, None)
            if c_ is not None:
                setattr(c_, "_attn_implementation", "eager")
        model = MultiModalityCausalLM.from_pretrained(mid, config=cfg, trust_remote_code=True).to(dt).to(dev).eval()

        def ans(img, q):
            conv = [{"role": "User", "content": "<image_placeholder>\n" + q, "images": ["x"]},
                    {"role": "Assistant", "content": ""}]
            p = proc(conversations=conv, images=[img], force_batchify=True).to(dev)
            emb = model.prepare_inputs_embeds(**p)
            out = model.language_model.generate(inputs_embeds=emb, attention_mask=p.attention_mask,
                                                pad_token_id=tok.eos_token_id, bos_token_id=tok.bos_token_id,
                                                eos_token_id=tok.eos_token_id, max_new_tokens=MAXTOK,
                                                do_sample=False, use_cache=True)
            return tok.decode(out[0].cpu().tolist(), skip_special_tokens=True)
        return ans
    if kind == "deepseek_vl":
        from deepseek_vl.models import VLChatProcessor
        proc = VLChatProcessor.from_pretrained(mid)
        tok = proc.tokenizer
        model = T.AutoModelForCausalLM.from_pretrained(mid, trust_remote_code=True).to(dt).to(dev).eval()

        def ans(img, q):
            conv = [{"role": "User", "content": "<image_placeholder>" + q, "images": ["x"]},
                    {"role": "Assistant", "content": ""}]
            p = proc(conversations=conv, images=[img], force_batchify=True).to(dev)
            emb = model.prepare_inputs_embeds(**p)
            out = model.language_model.generate(inputs_embeds=emb, attention_mask=p.attention_mask,
                                                pad_token_id=tok.eos_token_id, bos_token_id=tok.bos_token_id,
                                                eos_token_id=tok.eos_token_id, max_new_tokens=MAXTOK,
                                                do_sample=False, use_cache=True)
            return tok.decode(out[0].cpu().tolist(), skip_special_tokens=True)
        return ans
    if kind == "coca":
        import open_clip                                   # 12-31: the hf-hub id has no open_clip_config.json
        model, _, pre = open_clip.create_model_and_transforms("coca_ViT-B-32", pretrained="laion2b_s13b_b90k")
        model = model.to(dev).eval()
        tokz = open_clip.get_tokenizer("coca_ViT-B-32")

        def ans(img, q):
            ops = opts_of(q)
            import re
            subj = re.search(r"the (\w+) object", q).group(1)
            texts = [f"a {subj} {o}" for o in ops] if "shape" in q else \
                [f"a {o} object next to a {subj} object" for o in ops]
            with torch.autocast("cuda", dtype=dt):
                fi = model.encode_image(pre(img)[None].to(dev))
                ft = model.encode_text(tokz(texts).to(dev))
            sim = (torch.nn.functional.normalize(fi, dim=-1) @ torch.nn.functional.normalize(ft, dim=-1).T)[0]
            return ops[int(sim.argmax())]
        return ans
    if kind == "openflamingo":
        from huggingface_hub import hf_hub_download
        from open_flamingo import create_model_and_transforms
        model, pre, tok = create_model_and_transforms(
            clip_vision_encoder_path="ViT-L-14", clip_vision_encoder_pretrained="openai",
            lang_encoder_path="anas-awadalla/mpt-1b-redpajama-200b", tokenizer_path="anas-awadalla/mpt-1b-redpajama-200b",
            cross_attn_every_n_layers=1)
        model.load_state_dict(torch.load(hf_hub_download(mid, "checkpoint.pt"), map_location="cpu"), strict=False)
        model = model.to(dev).eval()
        tok.padding_side = "left"

        def ans(img, q):
            vx = pre(img)[None, None, None].to(dev)
            lx = tok([f"<image>Question: {q} Short answer:"], return_tensors="pt").to(dev)
            out = model.generate(vision_x=vx, lang_x=lx["input_ids"], attention_mask=lx["attention_mask"],
                                 max_new_tokens=MAXTOK, num_beams=1)
            return tok.decode(out[0, lx["input_ids"].shape[1]:], skip_special_tokens=True)
        return ans
    if kind == "got":
        proc = T.AutoProcessor.from_pretrained(mid)
        model = T.AutoModelForImageTextToText.from_pretrained(mid, torch_dtype=dt).to(dev).eval()

        def ans(img, q):
            inp = proc(img, return_tensors="pt").to(dev)
            inp["pixel_values"] = inp["pixel_values"].to(dt)
            out = model.generate(**inp, do_sample=False, tokenizer=proc.tokenizer, stop_strings="<|im_end|>",
                                 max_new_tokens=32)
            return proc.decode(out[0, inp["input_ids"].shape[1]:], skip_special_tokens=True)
        return ans
    if kind == "donut":
        proc = T.DonutProcessor.from_pretrained(mid)
        model = T.VisionEncoderDecoderModel.from_pretrained(mid).to(dev).eval()

        def ans(img, q):
            px = proc(img, return_tensors="pt").pixel_values.to(dev)
            ids = proc.tokenizer("<s_synthdog>", add_special_tokens=False, return_tensors="pt").input_ids.to(dev)
            out = model.generate(px, decoder_input_ids=ids, max_length=32, do_sample=False,
                                 pad_token_id=proc.tokenizer.pad_token_id, eos_token_id=proc.tokenizer.eos_token_id)
            return proc.batch_decode(out, skip_special_tokens=True)[0].replace("<s_synthdog>", "")
        return ans
    if kind == "deepseek_ocr":
        tok = T.AutoTokenizer.from_pretrained(mid, trust_remote_code=True)
        model = T.AutoModel.from_pretrained(mid, trust_remote_code=True, use_safetensors=True,
                                            _attn_implementation="eager").to(dt).to(dev).eval()
        outd = tmp / "out"
        outd.mkdir(exist_ok=True)

        def ans(img, q):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                r = model.infer(tok, prompt="<image>\nFree OCR. ", image_file=path_of(img), output_path=str(outd),
                                base_size=1024, image_size=640, crop_mode="OCR-2" in mid, save_results=False,
                                eval_mode=True)
            return r if isinstance(r, str) and r else buf.getvalue()
        return ans
    raise RuntimeError("loader not wired (repository-specific pipeline; code cloned to ext/)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--max-min", type=float, default=60)
    a = ap.parse_args()
    kind, cands, term, repo, note = MODELS[a.model]
    run = make_run(f"vlm_{a.model}", "VLM_A", "S-infer", a.max_min)
    dev = torch.device("cuda")
    try:
        repo_dir = clone(repo, a.model) if repo else None
        mid = resolve(cands, term)
        note += f"; weights {mid}" + (f"; code {repo}" if repo else "")
        ans = build(kind, mid, dev, repo_dir)
        if a.model in OCR:
            words = word_scenes()
            with torch.no_grad():
                st = all(ans(img, "") == ans(img, "") for img, _ in words[:5])
                right, reps = 0, []
                for k, (img, w) in enumerate(words):
                    r = ans(img, "")
                    reps.append(r)
                    right += w in r.lower().replace(" ", "")
                    if k % 20 == 0:
                        run.log(k, acc=right / (k + 1))
                    if run.out_of_time():
                        break
            acc = right / len(reps)
            ok = st and acc > 0.05
            return finish(run, "pass" if ok else "fail", "stable, accuracy above chance" if ok else
                          ("repeated output differs" if not st else "accuracy not above chance"),
                          "word read accuracy (100 synthetic 6-letter word images)", round(acc, 4), 0.05,
                          note + f"; examples {reps[:3]}; pass threshold 0.05 (chance about 0)")
        data = scenes()
        qs = [(img, q) for img, qq in data for q in qq]
        with torch.no_grad():
            st = all(ans(img, q[0]) == ans(img, q[0]) for img, q in qs[:5])
            right, n_ok, kinds = 0, 0, {"shape": [0, 0], "relation": [0, 0]}
            for k, (img, (q, opts, gold)) in enumerate(qs):
                p = pick(ans(img, q), opts)
                n_ok += p is not None
                hit = p == gold
                right += hit
                kk = "shape" if k % 2 == 0 else "relation"
                kinds[kk][0] += hit
                kinds[kk][1] += 1
                if k % 20 == 0:
                    run.log(k, acc=right / (k + 1))
                if run.out_of_time():
                    break
        n = sum(v[1] for v in kinds.values())
        acc = right / n
        chance = 0.5 * 0.5 + 0.5 * 0.2
        ok = st and acc > chance
        sub = ", ".join(f"{k} {v[0] / max(1, v[1]):.3f}" for k, v in kinds.items())
        return finish(run, "pass" if ok else "fail", "stable, accuracy above chance" if ok else
                      ("repeated output differs" if not st else "accuracy not above chance"),
                      "accuracy (synthetic Sort-of-CLEVR, 200 questions)", round(acc, 4), chance,
                      note + f"; {sub}; parsable replies {n_ok}/{n}")
    except Exception as e:
        return finish(run, "blocked", f"{type(e).__name__}: {str(e)[:300]}", notes=note)
    finally:
        if os.environ.get("VLM_CLEANUP") and "mid" in locals():             # Phase 4 weights: free the disk
            import shutil
            d = Path(os.environ.get("HF_HOME", "")) / "hub" / ("models--" + mid.replace("/", "--"))
            shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    main()
