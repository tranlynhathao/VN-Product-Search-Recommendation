"""The ONNX encoders, run here exactly as the browser runs them (same files, pinned revisions)."""
import os, json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.numpy import load_file
from tokenizers import Tokenizer

D = Path(os.environ.get("DATA_DIR", Path(__file__).resolve().parents[1] / "work"))
# name: (repo, revision, model file)
MODELS = {
    "e5": ("Xenova/multilingual-e5-small", "761b726dd3", "onnx/model_quantized.onnx"),
    "mclip": ("sentence-transformers/clip-ViT-B-32-multilingual-v1", "58edf8cada", "onnx/model_qint8_arm64.onnx"),
    "clip_vision": ("Xenova/clip-vit-base-patch32", "6b7c523703", "onnx/vision_model_quantized.onnx"),
    "clip_vision_fp32": ("Xenova/clip-vit-base-patch32", "6b7c523703", "onnx/vision_model.onnx"),
    "siglip_text": ("onnx-community/siglip2-base-patch16-224-ONNX", "dedd1e3500", "onnx/text_model_quantized.onnx"),
    # full precision: the int8 file drifts too far (mean cosine 0.76, eval/int8_vision.json) to build an index from
    "siglip_vision": ("onnx-community/siglip2-base-patch16-224-ONNX", "dedd1e3500", "onnx/vision_model.onnx"),
}
MEAN = {"clip_vision": ([0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]),
        "siglip_vision": ([0.5] * 3, [0.5] * 3)}


def get(name, file=None):
    repo, rev, default = MODELS[name]
    return hf_hub_download(repo, file or default, revision=rev)


def session(name):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    return ort.InferenceSession(get(name), opts, providers=["CPUExecutionProvider"])


def unit(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)


class Text:
    def __init__(self, name):
        self.name, self.net = name, session(name)
        self.tok = Tokenizer.from_file(get(name, "tokenizer.json"))
        self.tok.no_padding()  # some files pad by themselves, and the mask below would count the padding as words
        cfg = json.loads(Path(get(name, "config.json")).read_text()) if name != "siglip_text" else {}
        self.pad = cfg.get("pad_token_id", 0)
        self.dense = load_file(get(name, "2_Dense/model.safetensors"))["linear.weight"] if name == "mclip" else None

    def __call__(self, texts, batch=32, max_len=128):
        if self.name == "siglip_text":
            texts, max_len = [t.lower() for t in texts], 64
        self.tok.enable_truncation(max_len)
        order = np.argsort([len(t) for t in texts])
        out = [None] * len(texts)
        names = {i.name for i in self.net.get_inputs()}
        for s in range(0, len(texts), batch):
            idx = order[s:s + batch]
            enc = self.tok.encode_batch([texts[i] for i in idx])
            n = max_len if self.name == "siglip_text" else max(len(e.ids) for e in enc)
            ids = np.full((len(enc), n), self.pad, np.int64)
            mask = np.zeros_like(ids)
            for r, e in enumerate(enc):
                ids[r, :len(e.ids)], mask[r, :len(e.ids)] = e.ids[:n], 1
            feed = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
            res = self.net.run(None, {k: v for k, v in feed.items() if k in names})
            if self.name == "siglip_text":
                v = res[-1]  # pooler_output
            else:
                v = (res[0] * mask[..., None]).sum(1) / mask.sum(1, keepdims=True)
                if self.dense is not None:
                    v = v @ self.dense.T
            for r, i in enumerate(idx):
                out[i] = v[r]
        return unit(np.array(out, np.float32))


def pixels(path, name):
    im = Image.open(path).convert("RGB")
    if name.startswith("clip"):
        w, h = im.size
        k = 224 / min(w, h)
        im = im.resize((max(224, round(w * k)), max(224, round(h * k))), Image.BICUBIC)
        left, top = (im.width - 224) // 2, (im.height - 224) // 2
        im = im.crop((left, top, left + 224, top + 224))
    else:
        im = im.resize((224, 224), Image.BILINEAR)
    mean, std = MEAN[name.removesuffix("_fp32")]
    return ((np.asarray(im, np.float32) / 255 - mean) / std).transpose(2, 0, 1).astype(np.float32)


def images(paths, name, batch=16):
    net, out = session(name), []
    for s in range(0, len(paths), batch):
        x = np.stack([pixels(p, name) for p in paths[s:s + batch]])
        res = net.run(None, {net.get_inputs()[0].name: x})
        out.append(res[-1])
    return unit(np.concatenate(out))
