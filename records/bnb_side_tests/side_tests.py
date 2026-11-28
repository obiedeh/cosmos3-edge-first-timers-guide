import os, sys, json, gc, time, platform
sys.argv = ["x"]
os.environ["NB"] = os.path.expanduser("~/github/cosmos3-edge-first-timers-guide/cosmos3_edge_first_timers_guide.ipynb")
exec(open("/mnt/backup/cosmos3-edge-first-timers-guide/harness.py").read())
import torch, transformers, bitsandbytes, accelerate
from transformers import BitsAndBytesConfig
# vision module names, to skip from quantization
names = sorted({n.split(".")[0] + "." + n.split(".")[1] for n, _ in model.named_modules() if n.count(".") >= 1})
vis = [n for n in names if "visual" in n or "vision" in n]
mm = [n for n in names if "merger" in n or "projector" in n]
def probe(m):
    codes = codes_read(ask(READ_CODES, image=LABEL_IMAGE, max_vision_tokens=1024, max_new_tokens=80, use_model=m)["text"])
    d = ask("Describe this image in detail.", image=ROBOT_IMAGE, max_new_tokens=60, use_model=m)
    t = ask("What is the capital of France? Answer in one word.", max_new_tokens=8, use_model=m)
    return {"codes_of_6_at_1024": codes, "description_start": d["text"][:120], "text_only_answer": t["text"][:60]}
rows = [{"variant": "float16 reference", **probe(model)}]
held = torch.cuda.memory_allocated()
variants = [
 ("nf4, compute float16 (notebook Part 16)", dict(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)),
 ("nf4, compute bfloat16", dict(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)),
 ("fp4, compute float16", dict(load_in_4bit=True, bnb_4bit_quant_type="fp4", bnb_4bit_compute_dtype=torch.float16)),
 ("nf4, compute float16, vision tower and lm_head kept in 16-bit", dict(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16, llm_int8_skip_modules=vis + ["lm_head"])),
 ("8-bit (LLM.int8)", dict(load_in_8bit=True)),
]
for name, kw in variants:
    r = {"variant": name}
    try:
        t0 = time.time()
        other = transformers.AutoModelForImageTextToText.from_pretrained(MODEL_ID, device_map="auto", quantization_config=BitsAndBytesConfig(**kw))
        r["weights_gb"] = round((torch.cuda.memory_allocated() - held) / 1e9, 2)
        r.update(probe(other))
        del other
    except Exception as e:
        r["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    gc.collect(); torch.cuda.empty_cache()
    print(json.dumps(r), flush=True); rows.append(r)
out = {"date": time.strftime("%Y-%m-%d"), "machine": "rtx-5090-workstation", "model": "nvidia/Cosmos3-Edge",
       "versions": {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
                    "transformers": transformers.__version__, "bitsandbytes": bitsandbytes.__version__, "accelerate": accelerate.__version__},
       "gpu": torch.cuda.get_device_name(0), "skipped_vision_modules": vis, "rows": rows}
json.dump(out, open("bnb_side_tests.json", "w"), indent=1)
print("DONE")
