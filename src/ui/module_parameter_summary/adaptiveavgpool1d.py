def get_adaptiveavgpool1d_summary(module, resolved_channels=None):
    output_size = module.params.get("output_size", 1)
    return f"output_size={output_size}"