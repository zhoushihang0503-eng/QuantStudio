"""Portable QuantStudio forward model. Input tensors are preprocessed by the caller."""
import json
from pathlib import Path
import uuid
import torch
from core.model_builder import build_model
from core.training_plan import workflow_from_dict


def load_forward(path):
    pack=torch.load(path,map_location='cpu',weights_only=True)
    spec=pack['manifest']
    graph=spec['workflow']
    if spec['format']!='QuantStudioV2.1' or graph['modules'][-1]['name']!='Output':
        raise ValueError('Invalid Output package')
    net,loss=build_model(workflow_from_dict(graph))
    if loss is not None:raise ValueError('Unexpected training node')
    net.load_state_dict(pack['weights'],strict=True)
    return net.eval(),spec


@torch.no_grad()
def export_forward(predictor):
    nodes=predictor.plan['workflow']['modules']
    end=next(i for i,node in enumerate(nodes) if node['name']=='Output')
    spec=dict(format='QuantStudioV2.1',workflow=dict(modules=nodes[:end+1]),
              output=predictor.output_spec,task=predictor.task,
              x_shape=predictor.data_meta['x_shape'],normalization=predictor.normalization,
              threshold=predictor.data_meta.get('threshold'),target_shape=predictor.data_meta.get('target_shape'),
              class_names=predictor.class_names)
    directory=Path(predictor.run_dir)/'reports'
    directory.mkdir(exist_ok=True)
    file=directory/('forward-'+uuid.uuid4().hex[:12]+'.pt')
    pending=file.with_suffix('.partial')
    try:
        torch.save(dict(manifest=json.loads(json.dumps(spec)),weights=predictor.model.state_dict()),pending)
        net,_=load_forward(pending)
        generator=torch.Generator().manual_seed(7)
        for size in (1,3):
            x=torch.rand(size,*spec['x_shape'],generator=generator)
            torch.testing.assert_close(net(x),predictor.model(x),atol=1e-6,rtol=1e-5)
        pending.rename(file)
    finally:
        pending.unlink(missing_ok=True)
    return file
