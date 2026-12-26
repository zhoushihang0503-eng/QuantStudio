from core.workflow import WorkflowModule
CE='CrossEntropyLoss'
BCE='BCEWithLogitsLoss'
REG=['MSELoss','L1Loss']
TASKS={
 'multiclass':('Multiclass classification','多分类',[CE],'N × K','Accuracy · Precision · Recall'),
 'regression':('Regression','回归',REG,'N × 1','MAE · RMSE · R²'),
 'binary':('Binary classification','二分类',[BCE],'N × 1','Precision · Recall · F1'),
 'multilabel':('Multi-label classification','多标签分类',[BCE],'N × K','Micro F1 · Hamming loss'),
 'multioutput_regression':('Multi-output regression','多输出回归',REG,'N × D','MAE · RMSE'),
 'forecasting':('Forecasting','时间序列预测',REG,'N × P × D','MAE · RMSE'),
 'reconstruction':('Reconstruction','重建',REG,'X → X','MAE · RMSE'),
 'denoising':('Denoising','去噪',REG,'X → clean X','MAE · RMSE'),
 'anomaly_detection':('Anomaly detection','异常检测',REG,'X → X','Reconstruction error · P95'),
 'sequence_labeling':('Sequence labeling','序列标注',[CE],'N × K × L','Token accuracy · mIoU'),
 'segmentation':('Segmentation','语义分割',[CE],'N × K × H × W','Pixel accuracy · mIoU')
}
NAMES=['MLP','CNN','Residual CNN','Conv1d','GRU','Transformer','LSTM']

def template(index,task,loss,k=10,features=8,explicit=False):
    def layer(n,**p):return WorkflowModule(n,p)
    image=layer('Input',output_format='image',in_channels=1,height=28,width=28)
    vector=layer('Input',output_format='feature_vector',in_features=features)
    sequence=layer('Input',output_format='sequence',in_channels=1,seq_len=32)
    def conv(d,o):return layer('Conv'+str(d)+'d',in_channels='auto',out_channels=o,kernel_size=3,stride=1,padding='same',extra_params=[])
    def fc(o):return layer('Linear',in_features='auto',out_features=o,bias=True)
    relu=layer('ReLU')
    pool=layer('AdaptiveAvgPool1d',output_size=1)
    flat=layer('Flatten')
    hidden=[
        [vector,fc(64),relu],
        [image,conv(2,16),relu,layer('MaxPool2d',kernel_size=2,stride=None,padding=0,dilation=1,return_indices=False,ceil_mode=False),flat],
        [image,layer('ResidualBlock2d',out_channels=16,stride=1,projection='auto'),layer('AdaptiveAvgPool2d',output_size=1),flat],
        [sequence,conv(1,16),layer('GELU'),pool,flat],
        [sequence,layer('GRU'),pool,flat],
        [sequence,conv(1,16),layer('TransformerEncoderLayer'),pool,flat],
        [sequence,layer('LSTM',input_size='auto',hidden_size=32,num_layers=1,
                        dropout=0.,bidirectional=False,extra_params=[]),pool,flat]
    ][index]
    layers=hidden+[fc(1 if task in ('regression','binary') else k)]
    if task in ('reconstruction','anomaly_detection','denoising','segmentation'):
        layers=[image,conv(2,16),relu,conv(2,k if task=='segmentation' else 1)]
    if task=='sequence_labeling':layers=[sequence,conv(1,16),relu,conv(1,k)]
    if explicit and task in ('multiclass','segmentation','sequence_labeling'):
        layers.append(layer('Softmax',dim=0))
    if explicit and task in ('binary','multilabel'):
        layers.append(layer('Sigmoid'))
    layers.append(layer('Output'))
    if task in ('multiclass','regression'):
        p=dict(reduction='mean')
        if loss==CE:p.update(num_classes='auto',ignore_index=-100,label_smoothing=0.)
        layers.append(layer(loss,**p))
    return layers