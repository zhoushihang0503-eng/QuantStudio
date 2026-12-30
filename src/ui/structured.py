import numpy as np
import pyqtgraph as pg


def attach(widget,folder):
    with np.load(folder/'diagnostics.npz') as data:
        if str(data['task']) in ('forecasting','multioutput_regression'):
            from ui.series_view import attach as attach_series
            return attach_series(widget,folder,data,str(data['task']))
        x,y,p=data['x'],data['target'],data['prediction']
        sal=data.get('saliency')
        counts=data.get('saliency_counts')
        task=str(data['task'])
    def show(unit):
        i=max(unit,0)
        if task in ('reconstruction','denoising','segmentation','sequence_labeling'):
            widget._glw.clear()
            for j,(name,values) in enumerate([('Input',x),('Target',y),('Prediction',p),('Absolute error',abs(p-y))]):
                a=values[i]
                if a.ndim==3:a=a[0]
                view=widget._glw.addPlot(row=j//2,col=j%2,title=name)
                if a.ndim==1:view.plot(a,pen='#215cc5')
                else:
                    img=pg.ImageItem(a,axisOrder='row-major')
                    img.setColorMap(pg.colormap.get('viridis'))
                    view.addItem(img)
                    view.invertY(True)
                    view.setAspectLocked(True)
        elif task=='anomaly_detection':
            plot=widget._new_plot('Reconstruction error')
            plot.plot(p[:,0],pen='#215cc5')
            ids=np.flatnonzero(p[:,1])
            plot.plot(ids,p[ids,0],pen=None,symbol='o',symbolBrush='#bc4321')
        else:
            plot=widget._new_plot('Target and prediction')
            plot.addLegend()
            for a,c,name in [(y,'#215cc5','Target'),(p,'#008775','Prediction')]:
                values=a[i].reshape(-1) if task=='forecasting' else a.reshape(len(a),-1)[:,i]
                plot.plot(values,pen=pg.mkPen(c,width=2),name=name)
    units=None
    if task in ('multilabel','multioutput_regression'):units=[f'Output {i+1}' for i in range(p.shape[1])]
    elif task not in ('binary','anomaly_detection'):units=[f'Sample {i+1}' for i in range(len(x))]
    widget._add_item(task.replace('_',' ').title(),show,units)
    if task in ('binary','multilabel','segmentation','sequence_labeling'):
        widget.add_saliency(sal, counts=counts)