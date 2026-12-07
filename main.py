"""Embarko & cloud entrypoint — sets single-thread BLAS/OMP and binds 0.0.0.0 on PORT immediately."""

import os
import sys
import traceback

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

print("[boot] importing app...", flush=True)
try:
    from app import app, start_background_warmup
except Exception:
    traceback.print_exc(file=sys.stderr)
    raise

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"[boot] starting MediTrack on 0.0.0.0:{port}", flush=True)
    start_background_warmup()
    app.run(host="0.0.0.0", port=port, debug=False, use_reloader=False, threaded=True)
