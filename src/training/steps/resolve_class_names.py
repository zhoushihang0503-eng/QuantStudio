def resolve_class_names(bundle, num_classes):
    names = getattr(bundle.meta, "class_names", None)
    if names and len(names) == num_classes:
        return [str(x) for x in names]
    return None