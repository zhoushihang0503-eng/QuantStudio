"""Infer the first canvas node from the same layout used by the data loader."""
from pathlib import Path
import numpy as np
import zipfile


def describe_shape(shape):
    dims=tuple(int(n) for n in shape)
    if not dims or min(dims)<1:raise ValueError('Missing sample dimensions')
    if len(dims)==1:
        return dict(output_format='feature_vector',in_features=dims[0])
    if len(dims)==2:
        return dict(output_format='sequence',in_channels=dims[0],seq_len=dims[1])
    if len(dims)==3:
        return dict(output_format='image',in_channels=dims[0],height=dims[1],width=dims[2])
    raise ValueError('Unsupported input rank')


def selected_array(w):
    files=w.numpy_x_files
    if not files:return None
    if Path(files[0]).suffix.lower()=='.npz':
        key=w.numpy_x_key_input.text().strip()
        if not key or len(files)!=1 or w.numpy_y_files:return None
        from training.data.archive import inspect_npz
        path=Path(files[0])
        stat=path.stat()
        token=(str(path),stat.st_size,stat.st_mtime_ns)
        cached=getattr(w.studio,'array_headers',None)
        headers=cached[1] if cached and cached[0]==token else inspect_npz(path)
        # Read X independently of labels, task, template and other arrays.
        raw,dtype=headers[key]
    else:
        key='X'
        shards=[]
        for file in files:
            if Path(file).suffix.lower()!='.npy':return None
            a=np.load(file,allow_pickle=False,mmap_mode='r')
            shards.append((a.shape,a.dtype))
            del a
        if len({shape[1:] for shape,_ in shards})!=1:return None
        raw=(sum(shape[0] for shape,_ in shards),*shards[0][0][1:])
        dtype=str(np.result_type(*(d for _,d in shards)))
    if not raw or raw[0]<1:return None
    shape=raw[1:]
    if len(shape)==2 and w.numpy_channel_check.isChecked():shape=(1,*shape)
    return key,raw,dtype,shape


def input_defaults(w):
    from ui.build_sample_input_page import collect_data_source_params
    from ui.build_input_definition_page import collect_input_definition_params
    p=collect_data_source_params(w)
    p.update(collect_input_definition_params(w))
    source=p['source']
    s=w.studio
    if source=='builtin':
        from training.data.vision import DATASETS
        image=DATASETS[p['dataset']][0]
        shape=(int(np.prod(image)),) if p['input_format']=='feature_vector' else image
    elif source=='demo':
        shape=[(s.inputs.value(),),(1,28,28),(1,28,28),(1,32),(1,32),(1,32),(1,32)][s.preset.currentIndex()]
    elif source=='events':
        from training.data.events import parse
        if not s.recipe:return {}
        spec=parse(s.recipe)
        shape=(len(spec['inputs']['channels']),spec['window']['length'])
    elif source=='numpy':
        data=selected_array(w)
        return describe_shape(data[-1]) if data else {}
    elif source in ('csv','parquet'):
        if not p.get('file_paths'):return {}
        fields=p.get('input_columns')
        if not fields:
            import pandas as pd
            file=p['file_paths'][0]
            if source=='csv':
                columns=pd.read_csv(file,nrows=0,sep='\t' if Path(file).suffix.lower()=='.tsv' else ',').columns
            else:
                from pyarrow.parquet import ParquetFile
                columns=ParquetFile(file).schema_arrow.names
            targets=[x.strip() for x in (p.get('label_column') or str(columns[-1])).split(',')]
            fields=[name for name in columns if name not in targets]
        shape=(len(fields),)
    else:return {}
    return describe_shape(shape)


def detect(w):
    try:return input_defaults(w)
    except (ValueError,TypeError,KeyError,IndexError,OSError,ImportError,EOFError,RuntimeError,zipfile.BadZipFile):
        return {}
