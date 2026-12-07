"""Assemble hf_release_orb/: OrbMol-distilled checkpoints, benchmarks, code and license (Apache-2.0).

    python jobs/build_release_orb.py            # then: python jobs/push_hf.py <org>/<repo> --dir hf_release_orb
"""
import hashlib, json, os, shutil, sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "hf_release_orb")
MODELS = {
    "orb_r0_F32L3": "round 0: MAD-CORE + ChEMBL OrbMol-optimization samples",
    "orb_r0_F64L3": "round 0, width 64, 4 epochs (MD active-learning committee member)",
    "orb_r0s1_F32L3": "round 0, seed 1, 5 epochs (MD active-learning committee member)",
    "orb_r1_F32L3": "round 1: + MD and optimization active learning (recommended)",
    "orb_r1_F64L3": "round 1, width 64, 8 epochs (accuracy reference)",
}
BENCH = {"eval_clean": "eval_clean/summary.json", "polish_clean": "polish_clean/summary.json"}
CODE = ["student/__init__.py", "student/painn.py", "student/calculator.py", "student/hybrid_opt.py",
        "teacher/__init__.py", "teacher/orb.py", "teacher/factory.py",
        "eval/__init__.py", "eval/md_opt.py", "eval/polish.py", "eval/teacher_md_check.py",
        "bench/latency.py", "tests/test_student.py", "tests/test_hybrid_opt.py", "requirements-orb.txt"]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    manifest = {}
    for name, desc in MODELS.items():
        src, dst = os.path.join(ROOT, "runs", name), os.path.join(OUT, "models", name)
        os.makedirs(dst)
        for f in ("best.pt", "last.pt", "log.jsonl"):
            shutil.copy2(os.path.join(src, f), dst)
        bench = {}
        for key, rel in BENCH.items():
            p = os.path.join(src, rel)
            if os.path.exists(p):
                shutil.copy2(p, os.path.join(dst, f"{key}_summary.json")); bench[key] = f"models/{name}/{key}_summary.json"
        ck = torch.load(os.path.join(src, "best.pt"), map_location="cpu", weights_only=False)
        a = ck["args"]
        manifest[name] = dict(
            description=desc, teacher="orb-v3-conservative-omol", hparams=ck["hparams"],
            n_params=int(sum(v.numel() for v in ck["state_dict"].values())), best_step=ck["val"].get("step"),
            training_data=a.get("packed"), source_weights=a.get("src_weights"),
            train_args={k: a[k] for k in ("lr", "epochs", "bs", "wE", "wF", "f0", "ema", "fmax_filter", "seed")},
            val_force_mae_meV_A={k.split("/")[0]: round(v, 1) for k, v in ck["val"].items() if k.endswith("/F_mae_meV_A")},
            benchmarks=bench, sha256=sha256(os.path.join(dst, "best.pt")))
    json.dump(manifest, open(os.path.join(OUT, "manifest.json"), "w"), indent=1)
    for rel in CODE:
        os.makedirs(os.path.dirname(os.path.join(OUT, rel)) or OUT, exist_ok=True)
        src = os.path.join(ROOT, rel)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(OUT, rel))
        elif rel.endswith("__init__.py"):
            open(os.path.join(OUT, rel), "w").close()  # packages for the release layout
        else:
            raise FileNotFoundError(src)
    lic = open(os.path.join(ROOT, "jobs", "release_orb", "LICENSE")).read()
    open(os.path.join(OUT, "LICENSE"), "w").write(lic)
    for f in ("README.md", "NOTICE"):
        shutil.copy2(os.path.join(ROOT, "jobs", "release_orb", f), OUT)
    print(json.dumps({k: (v["n_params"], v["val_force_mae_meV_A"].get("chembl_opt")) for k, v in manifest.items()}))


if __name__ == "__main__":
    sys.exit(main())
