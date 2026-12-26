from training.steps.make_loader import make_loader


def build_loaders(ctx):
    bundle = ctx.bundle
    ctx.train_loader = make_loader(
        bundle.train_X, bundle.train_y, ctx.loss_fn,
        ctx.batch_size, shuffle=True)
    ctx.val_loader = None
    if bundle.val_X is not None and len(bundle.val_X):
        ctx.val_loader = make_loader(
            bundle.val_X, bundle.val_y, ctx.loss_fn,
            ctx.batch_size, shuffle=False)