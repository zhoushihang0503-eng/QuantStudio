def get_adaptiveavgpool2d_summary(module, resolved_channels=None):
    output_size = module.params.get("output_size", 1)
    if isinstance(output_size, (tuple, list)):
        output_text = (
            "(" + ", ".join(str(item) for item in output_size) + ")"
        )
    else:
        output_text = str(output_size)
    return f"output_size={output_text}"