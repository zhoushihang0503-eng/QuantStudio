from dataclasses import replace
from torch import nn
from core.defaults import EXTRA
from core.shape_inference.tensor_shape import TensorShape


class Residual(nn.Module):
    def __init__(self,c,out_channels,stride,projection):
        super().__init__()
        o=out_channels
        need=c!=o or stride!=1
        if need and projection=='none':
            raise ValueError('Projection required')
        self.body=nn.Sequential(nn.Conv2d(c,o,3,stride,1),nn.BatchNorm2d(o),nn.ReLU(),
                                nn.Conv2d(o,o,3,1,1),nn.BatchNorm2d(o))
        self.skip=nn.Conv2d(c,o,1,stride) if need or projection=='always' else nn.Identity()

    def forward(self,x):
        return (self.body(x)+self.skip(x)).relu()


def params(module):
    return dict(EXTRA[module.name][1],**module.params)


def build(module,shape):
    name=module.name
    p=params(module)
    for k in ('num_channels','input_size','d_model'):
        if k in p:
            if p[k] not in ('auto',shape.channels):
                raise ValueError(f'{k} needs {shape.channels}')
            p[k]=shape.channels
    if name=='ResidualBlock2d':
        return Residual(shape.channels,**p)
    if p.get('return_indices'):
        raise ValueError('Indices require a second output port')
    if name=='TransformerEncoderLayer' and p['d_model']%p['nhead']:
        raise ValueError('Heads must divide channels')
    if name in ('RNN','GRU','TransformerEncoderLayer'):
        p['batch_first']=True
    if name=='PReLU' and p['num_parameters'] not in (1,shape.channels):
        raise ValueError('PReLU needs 1 or C parameters')
    if name=='GroupNorm' and shape.channels%p['num_groups']:
        raise ValueError('Groups must divide channels')
    return getattr(nn,name)(**p)


def infer(module,shape):
    if shape is None: raise ValueError('Missing input')
    n=module.name
    p=params(module)
    if n.endswith('2d') and not shape.height: raise ValueError('Expected NCHW')
    if (n.endswith('1d') or n in ('RNN','GRU','TransformerEncoderLayer')) and not shape.length:
        raise ValueError('Expected NCL')
    if n in ('RNN','GRU'):
        if p['input_size'] not in ('auto',shape.channels): raise ValueError('Input size mismatch')
        return replace(shape,channels=p['hidden_size']*(2 if p['bidirectional'] else 1))
    if n=='ResidualBlock2d':
        s=p['stride']
        if s<1 or (p['projection']=='none' and (s!=1 or p['out_channels']!=shape.channels)):
            raise ValueError('Invalid stride or projection')
        return TensorShape(p['out_channels'],None,(shape.height+s-1)//s,(shape.width+s-1)//s)
    if 'Pool' in n:
        import torch
        dims=(shape.height,shape.width) if shape.height else (shape.length,)
        try:
            y=build(module,shape)(torch.empty(1,shape.channels,*dims,device='meta'))
        except Exception as e: raise ValueError(str(e)) from e
        if shape.height: return replace(shape,height=y.size(2),width=y.size(3))
        return replace(shape,length=y.size(2))
    if n=='GroupNorm' and (p['num_groups']<1 or shape.channels%p['num_groups']):
        raise ValueError('Groups must divide channels')
    if n=='TransformerEncoderLayer' and (p['nhead']<1 or shape.channels%p['nhead']):
        raise ValueError('Heads must divide channels')
    return replace(shape)


def summary(module,*args,**kwargs):
    return ', '.join(f'{k}: {v}' for k,v in params(module).items())