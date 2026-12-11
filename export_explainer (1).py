"""
export_explainer.py  -  turns the trained adapter into an Ollama model called "explainer-q4".

Run from the project root, with Ollama RUNNING (open the Ollama app first):
    venv_llm\\Scripts\\python.exe export_explainer.py

Steps (all automatic):
  1. merge the LoRA adapter into the base model (on CPU, no GPU needed)  -> models\\explainer_merged
  2. write models\\Modelfile
  3. ollama create explainer-q4 -q q4_K_M      (llama.cpp shrinks it to about 1 GB)
  4. smoke test: ask the new model about one real test day

Options: --skip-merge (reuse an existing merge), --name explainer-q4,
         --quant q5_K_M   (bigger, better quality; use only if the Q4 answers look poor),
         --device cuda    (merge on the GPU if the CPU merge runs out of RAM)
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

MODELFILE = '''FROM {merged}
TEMPLATE """{{{{- range .Messages }}}}<|im_start|>{{{{ .Role }}}}
{{{{ .Content }}}}<|im_end|>
{{{{ end }}}}<|im_start|>assistant
"""
PARAMETER stop "<|im_end|>"
PARAMETER stop "<|im_start|>"
SYSTEM """{system}"""
PARAMETER temperature 0.2
PARAMETER num_ctx 2048
'''


def find_ollama():
    exe = shutil.which("ollama")
    if exe:
        return exe
    for p in (os.path.expandvars(r"%LOCALAPPDATA%\Programs\Ollama\ollama.exe"),
              r"C:\Program Files\Ollama\ollama.exe", r"D:\Ollama\ollama.exe"):
        if os.path.exists(p):
            return p
    return None


def server_up():
    try:
        with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=3):
            return True
    except Exception:
        return False


def merge(adapter, merged, device):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print("1/4  Merging adapter into the base model (%s, takes 2-5 minutes)..." % device)
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.float16, device_map={"": device}, low_cpu_mem_usage=True)
    model = PeftModel.from_pretrained(base, str(adapter))
    model = model.merge_and_unload()
    merged.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(merged), safe_serialization=True)
    AutoTokenizer.from_pretrained(BASE_MODEL).save_pretrained(str(merged))
    print("     merged model saved to", merged)


def _download(url, dest):
    req = urllib.request.Request(url, headers={"User-Agent": "explainer-export"})
    print("     downloading", url.split("/")[-1], "...")
    with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
        shutil.copyfileobj(r, f)


def get_llama_cpp(tools):
    """Download llama.cpp (source for the converter + the Windows quantize program). Returns (convert.py, llama-quantize.exe)."""
    import zipfile
    tools.mkdir(parents=True, exist_ok=True)
    src_dir, bin_dir = tools / "src", tools / "bin"

    def find(root, name):
        for p in root.rglob(name):
            return p
        return None

    convert = find(src_dir, "convert_hf_to_gguf.py") if src_dir.exists() else None
    quant = find(bin_dir, "llama-quantize.exe") if bin_dir.exists() else None
    if convert and quant:
        return convert, quant

    req = urllib.request.Request("https://api.github.com/repos/ggml-org/llama.cpp/releases/latest",
                                 headers={"User-Agent": "explainer-export"})
    with urllib.request.urlopen(req, timeout=60) as r:
        rel = json.loads(r.read().decode("utf-8"))
    tag = rel["tag_name"]
    assets = [a for a in rel["assets"] if a["name"].endswith(".zip") and "win" in a["name"] and "x64" in a["name"]
              and not any(k in a["name"] for k in ("cuda", "vulkan", "hip", "sycl", "opencl", "cudart"))]
    assets.sort(key=lambda a: (0 if "cpu" in a["name"] else 1 if "avx2" in a["name"] else 2))
    if not assets:
        raise RuntimeError("no Windows program found in release " + tag)
    if not convert:
        z = tools / "src.zip"
        _download("https://github.com/ggml-org/llama.cpp/archive/refs/tags/%s.zip" % tag, z)
        with zipfile.ZipFile(z) as zf:
            zf.extractall(src_dir)
        z.unlink()
        convert = find(src_dir, "convert_hf_to_gguf.py")
    if not quant:
        z = tools / "bin.zip"
        _download(assets[0]["browser_download_url"], z)
        with zipfile.ZipFile(z) as zf:
            zf.extractall(bin_dir)
        z.unlink()
        quant = find(bin_dir, "llama-quantize.exe")
    if not (convert and quant):
        raise RuntimeError("could not find the converter or llama-quantize.exe after download")
    return convert, quant


def make_gguf(merged, quant_type, tools):
    """merged safetensors -> models/explainer-<quant>.gguf using llama.cpp. Returns the path."""
    print("     installing the converter's Python helper (gguf)...")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gguf", "sentencepiece", "pyyaml"], check=False)
    convert, quant = get_llama_cpp(tools)
    f16 = Path("models/explainer-f16.gguf")
    out = Path("models/explainer-%s.gguf" % quant_type.lower().replace("_", "-"))
    print("     converting to GGUF (fp16, about 3 GB, 1-3 minutes)...")
    r = subprocess.run([sys.executable, str(convert), str(merged), "--outfile", str(f16), "--outtype", "f16"])
    if r.returncode != 0 or not f16.exists():
        raise RuntimeError("convert_hf_to_gguf.py failed")
    print("     shrinking to %s ..." % quant_type)
    r = subprocess.run([str(quant), str(f16), str(out), quant_type])
    if r.returncode != 0 or not out.exists():
        raise RuntimeError("llama-quantize failed")
    print("     %s = %.2f GB" % (out, out.stat().st_size / 1e9))
    return out


def smoke_test(name, n=5):
    sys.path.insert(0, os.getcwd())
    from src.explain import SYSTEM_PROMPT, find_unsupported, has_four_parts
    from src.evidence import packet_to_prompt
    p = Path("data/explain/packets_test.jsonl")
    if not p.exists():
        print("     (no test packets found, skipping the smoke test)")
        return
    packets = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    flagged = [x for x in packets if "Medium(" in json.dumps(x) or "High(" in json.dumps(x)]
    chosen = (flagged + packets)[:n]
    ok = 0
    for i, packet in enumerate(chosen, 1):
        body = json.dumps({"model": name, "stream": False,
                           "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                                        {"role": "user", "content": packet_to_prompt(packet)}]}).encode("utf-8")
        req = urllib.request.Request("http://localhost:11434/api/chat", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            text = json.loads(r.read().decode("utf-8"))["message"]["content"].strip()
        four = has_four_parts(text)
        bad = find_unsupported(text, packet)
        ok += bool(four and not bad)
        if i == 1:
            print("\n----- sample answer -----\n" + text + "\n-------------------------")
        print("test %d/%d: four parts=%s | unsupported facts=%s" % (i, len(chosen), four, bad or "none"))
    print("\n%d of %d answers have the 4-part format and only supported facts." % (ok, len(chosen)))
    print("(An occasional unsupported fact is fine: the GUI checks every answer and falls back to the template.)")
    if ok < len(chosen) - 1:
        print("Format is slipping. Rerun with:  --quant q5_K_M")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="models/explainer_lora")
    ap.add_argument("--merged", default="models/explainer_merged")
    ap.add_argument("--name", default="explainer-q4")
    ap.add_argument("--skip-merge", action="store_true")
    ap.add_argument("--quant", default="q4_K_M", help="q4_K_M (default, ~1 GB) or q5_K_M")
    ap.add_argument("--no-quant", action="store_true", help="skip llama.cpp; use the full-size model")
    ap.add_argument("--device", default="cpu", help="cpu (default) or cuda")
    args = ap.parse_args()

    adapter, merged = Path(args.adapter), Path(args.merged)
    if not (adapter / "adapter_model.safetensors").exists():
        sys.exit("Adapter not found in %s. Train first (train_explainer.py)." % adapter)
    exe = find_ollama()
    if not exe:
        sys.exit("Ollama was not found. Install it from ollama.com, open the app, then run this again.")
    if not server_up():
        sys.exit("Ollama is not running. Open the Ollama app (system tray icon), wait 10 seconds, run this again.")

    if args.skip_merge and (merged / "model.safetensors").exists():
        print("1/4  Using the existing merged model.")
    else:
        merge(adapter, merged, args.device)

    print("2/4  Making the GGUF file with llama.cpp (%s)..." % args.quant)
    gguf = None
    if not args.no_quant:
        try:
            gguf = make_gguf(merged, args.quant, Path("tools/llama.cpp"))
        except Exception as e:
            print("\nCould not make the %s file automatically: %s" % (args.quant, e))
            print("Falling back to the full-size model (3 GB, same answers, a bit slower).")
    source = gguf if gguf else merged

    print("3/4  Writing Modelfile and creating the Ollama model...")
    mf = Path("models/Modelfile")
    sys.path.insert(0, os.getcwd())
    from src.explain import SYSTEM_PROMPT
    mf.write_text(MODELFILE.format(merged=str(Path(source).resolve()).replace("\\", "/"),
                                   system=SYSTEM_PROMPT.replace('"', "'")), encoding="utf-8")
    r = subprocess.run([exe, "create", args.name, "-f", str(mf)])
    if r.returncode != 0:
        print("\n'ollama create' failed. Paste the error above into the chat.")
        sys.exit(1)
    subprocess.run([exe, "list"])
    print("     (the SIZE column above is the model size; Q4_K_M should be about 1 GB)")

    print("4/4  Smoke test...")
    smoke_test(args.name)
    print("\nDone. The GUI will now use the local model automatically (python app.py).")


if __name__ == "__main__":
    main()
