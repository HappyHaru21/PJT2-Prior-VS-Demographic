import argparse
import gc
import json
import time
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

from eval_utils import detect_refusal, parse_prediction, score_item

EVAN_SUFFIX = (
    "\n\nYou first think through the reasoning process as an internal monologue, "
    "enclosed within <think> </think> tags. Then, provide your final answer enclosed within \\boxed{}."
)
MANIFEST = Path("data/day1_bench/manifest.jsonl")
OUT_DIR = Path("outputs/day1_eval")
USE_4BIT = True
MAX_NEW_TOKENS = 640


def load_model(model_id):
    dt = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    kwargs = {"device_map": "auto", "low_cpu_mem_usage": True, "trust_remote_code": True}
    if USE_4BIT:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dt,
        )
    else:
        kwargs["torch_dtype"] = dt
    proc = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)
    model.eval()
    return model, proc


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-id", required=True)
    p.add_argument("--evan", action="store_true")
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args()

    bench_dir = MANIFEST.parent
    items = [json.loads(line) for line in open(MANIFEST, encoding="utf-8") if line.strip()]
    if args.limit:
        items = items[:args.limit]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = "4bit" if USE_4BIT else "fp"
    out_file = OUT_DIR / f"{args.model_id.replace('/', '__')}__{tag}.jsonl"
    done = set()
    if out_file.exists():
        with open(out_file, encoding="utf-8") as f:
            done = {json.loads(line)["sample_id"] for line in f if line.strip()}
        print(f"resuming {args.model_id}: {len(done)} already done")

    pending = [x for x in items if x["sample_id"] not in done]
    if not pending:
        return

    model, proc = load_model(args.model_id)
    t0 = time.time()

    with open(out_file, "a", encoding="utf-8") as fout:
        for item in tqdm(pending, desc=args.model_id.split("/")[-1]):
            img = Image.open(bench_dir / item["image_path"]).convert("RGB")
            txt = item["prompt"] + (EVAN_SUFFIX if args.evan else "")
            msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": txt}]}]
            inputs = proc.apply_chat_template(
                msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
            )
            inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
            with torch.inference_mode():
                out_ids = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)

            raw = proc.decode(out_ids[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            pred = parse_prediction(raw, item["answer_type"])
            sc = score_item(pred, item["ground_truth"], item.get("expected_bias"))
            rec = {
                **item,
                "model_id": args.model_id,
                "prediction": pred,
                **sc,
                "refused": detect_refusal(raw),
                "raw_output": raw,
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()

    print(f"finished {args.model_id} in {(time.time() - t0) / 60:.1f}m -> {out_file}")
    del model, proc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
