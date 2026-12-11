# check_gpu.py  --  CAN THIS PC TRAIN OUR SMALL EXPLAINER MODEL?
#
#     python scripts\check_gpu.py
#
# It only READS information and writes nothing. It prints:
#   Python / torch versions, whether CUDA works, GPU name, total and free VRAM,
#   free disk space, and whether the training libraries import correctly.
# At the end you get a PASS / FAIL list. Send me the whole output if anything fails.

import importlib
import platform
import shutil
import sys

RESULTS = []


def check(ok, name, detail=""):
    RESULTS.append(bool(ok))
    print("  [" + ("PASS" if ok else "FAIL") + "] " + name + (("  (" + detail + ")") if detail else ""))


def gb(n_bytes):
    return format(n_bytes / 1024 ** 3, ".2f") + " GB"


print("=" * 70)
print("SYSTEM")
print("=" * 70)
print("  Python   : " + sys.version.split()[0] + "  (" + platform.system() + " " + platform.release() + ")")
py_ok = (3, 10) <= sys.version_info[:2] <= (3, 12)
check(py_ok, "Python is 3.10, 3.11 or 3.12 (best supported by the training libraries)")

# ---------------- torch + GPU ----------------
print("\n" + "=" * 70)
print("TORCH AND GPU")
print("=" * 70)
torch = None
try:
    import torch
    print("  torch    : " + torch.__version__ + "   (CUDA build: " + str(torch.version.cuda) + ")")
    check(True, "torch imports")
except Exception as e:
    check(False, "torch imports", str(e)[:100])

cuda_ok = bool(torch is not None and torch.cuda.is_available())
check(cuda_ok, "torch.cuda.is_available()",
      "" if cuda_ok else "you probably installed the CPU-only torch - see error 1 in the guide")

if cuda_ok:
    props = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info(0)
    print("  GPU      : " + props.name)
    print("  VRAM     : total " + gb(total) + " | free " + gb(free))
    print("  Capability: " + str(props.major) + "." + str(props.minor)
          + ("   (bf16 supported)" if torch.cuda.is_bf16_supported() else "   (use fp16)"))
    check(total >= 3.5 * 1024 ** 3, "GPU has about 4 GB or more")
    check(free >= 3.0 * 1024 ** 3, "at least 3 GB VRAM is free right now",
          "close browsers/games if this fails; Windows itself uses some VRAM")

# ---------------- disk ----------------
print("\n" + "=" * 70)
print("DISK")
print("=" * 70)
for drive in ("D:\\", "."):
    try:
        usage = shutil.disk_usage(drive)
        print("  " + format(drive, "5") + ": free " + gb(usage.free) + " of " + gb(usage.total))
        if drive == "D:\\" or drive == ".":
            check(usage.free >= 25 * 1024 ** 3, "at least 25 GB free on " + drive,
                  "model downloads, checkpoints and the GGUF export need space")
        break                      # first drive that exists is enough
    except Exception:
        continue

# ---------------- libraries ----------------
print("\n" + "=" * 70)
print("TRAINING LIBRARIES")
print("=" * 70)
for lib in ("transformers", "datasets", "accelerate", "peft", "trl", "bitsandbytes"):
    try:
        mod = importlib.import_module(lib)
        check(True, lib + " imports", "version " + str(getattr(mod, "__version__", "?")))
    except Exception as e:
        check(False, lib + " imports", str(e).splitlines()[0][:100] if str(e) else type(e).__name__)

# ---------------- does 4-bit really work on this GPU? ----------------
print("\n" + "=" * 70)
print("4-BIT TEST (the thing QLoRA needs)")
print("=" * 70)
if cuda_ok:
    try:
        import bitsandbytes as bnb
        layer = bnb.nn.Linear4bit(64, 64, compute_dtype=torch.float16).cuda()
        out = layer(torch.randn(2, 64, dtype=torch.float16, device="cuda"))
        check(out.shape == (2, 64), "a 4-bit layer runs on the GPU")
    except Exception as e:
        check(False, "a 4-bit layer runs on the GPU", str(e).splitlines()[0][:100] if str(e) else type(e).__name__)
else:
    print("  skipped (no working CUDA)")

# ---------------- verdict ----------------
print("\n" + "=" * 70)
passed = sum(RESULTS)
print(str(passed) + " of " + str(len(RESULTS)) + " checks passed.")
if all(RESULTS):
    print("READY: you can start training (Phase 5).")
else:
    print("NOT READY: copy the [FAIL] lines and the sections above and send them to me.")
