from training import artifacts
from training.data.base import load_bundle


def load_data(ctx):
    ctx.bundle = load_bundle(ctx.plan["data_source"])
    if ctx.plan.get("data_fingerprint") and ctx.bundle.meta.fingerprint!=ctx.plan["data_fingerprint"]:
        raise ValueError("Dataset changed after preflight")
    import numpy as np
    if ctx.resume.get("enabled"):
        previous=artifacts.load_data_meta(ctx.resume["run_dir"])
        if previous.get("fingerprint") and previous["fingerprint"]!=ctx.bundle.meta.fingerprint:
            raise ValueError("Source data changed since checkpoint")
    folder=ctx.run_dir/"data"
    folder.mkdir(exist_ok=True)
    split=ctx.bundle.meta.split
    if "indices" in split:
        np.savez_compressed(folder/"splits.npz",**dict(zip(("train","val","test"),split["indices"])))
    if "mean" in ctx.bundle.meta.normalization:
        np.savez(folder/"transforms.npz",**ctx.bundle.meta.normalization)
    artifacts.save_data_meta(ctx.run_dir, ctx.bundle.meta.__dict__)