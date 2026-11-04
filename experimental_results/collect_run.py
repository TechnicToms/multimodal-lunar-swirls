"""Post-training pipeline for one re-trained model: wait for training to finish, export config / split /
training curves, run the Experiment-1 probe (stratified + LOCO + held-out) and the Experiment-2 evaluation
(reconstruction, coupling contrasts, deviation maps) on the held-out complex, into revision_results/<exp_dir>/."""
import os, sys, json, time, argparse, subprocess, shutil
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
from common import REVISION_DIR, RESULTS_DIR, PAPER_TEST_COMPLEX

HERE = os.path.dirname(os.path.abspath(__file__))


def training_curves(run_dir, out_dir):
    m = pd.read_csv(os.path.join(run_dir, "metrics.csv"))
    step_cols = [c for c in m.columns if c.endswith("_step") or c in ("step", "epoch", "lr-AdamW")]
    tr = m[m.get("train_loss_step").notna()][step_cols].rename(columns=lambda c: c.replace("_step", ""))
    tr.to_csv(os.path.join(out_dir, "training_curves.csv"), index=False)
    val_cols = [c for c in m.columns if c.startswith("val_loss")] + ["step", "epoch"]
    va = m[m.get("val_loss").notna()][val_cols] if "val_loss" in m else pd.DataFrame()
    va.to_csv(os.path.join(out_dir, "validation_curves.csv"), index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--exp_dir", required=True, help="e.g. exp2/runA_heldout_rainer-gamma or exp3/single_wac")
    ap.add_argument("--model_kind", default="mae", choices=["mae", "cnn"])
    ap.add_argument("--heldout_complex", default=PAPER_TEST_COMPLEX)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--full_probe", action="store_true", help="LOO/LOI conditions too (else base + pos only)")
    ap.add_argument("--skip_coupling", action="store_true")
    ap.add_argument("--recon_modes", nargs="*", default=["cross_modal_loo"])
    ap.add_argument("--n_jobs", type=int, default=10)
    ap.add_argument("--wait", action="store_true")
    args = ap.parse_args()

    run_dir = os.path.join(REVISION_DIR, "runs", args.run_name)
    out_dir = os.path.join(RESULTS_DIR, args.exp_dir)
    os.makedirs(out_dir, exist_ok=True)
    cfg_p = os.path.join(run_dir, "config.json")
    while args.wait and not (os.path.exists(cfg_p) and json.load(open(cfg_p)).get("finished")):
        time.sleep(120)
    for f in ["config.json", "split.json", "hparams.yaml"]:
        if os.path.exists(os.path.join(run_dir, f)):
            shutil.copy(os.path.join(run_dir, f), os.path.join(out_dir, f))
    training_curves(run_dir, out_dir)

    env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    probe = [sys.executable, os.path.join(HERE, "exp1_loco_probe.py"), "--tb_path", run_dir, "--model_kind", args.model_kind,
             "--heldout_complex", args.heldout_complex, "--out_dir", out_dir, "--tag", args.run_name, "--device", args.device,
             "--n_jobs", str(args.n_jobs), "--schemes", "stratified", "loco", "heldout"]
    if not args.full_probe:
        probe.append("--no_loo_loi")
    subprocess.run(probe, check=True, env=env)
    ev = [sys.executable, os.path.join(HERE, "exp2_eval.py"), "--tb_path", run_dir, "--model_kind", args.model_kind,
          "--heldout_complex", args.heldout_complex, "--out_dir", out_dir, "--device", args.device, "--recon_modes", *args.recon_modes]
    if args.skip_coupling:
        ev.append("--skip_coupling")
    subprocess.run(ev, check=True, env=env)
    print("collected", args.run_name, "->", out_dir)


if __name__ == "__main__":
    main()
