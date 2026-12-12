from training import artifacts
from training.data.base import load_bundle


def load_data(ctx):
    ctx.bundle = load_bundle(ctx.plan["data_source"])
    artifacts.save_data_meta(ctx.run_dir, ctx.bundle.meta.__dict__)