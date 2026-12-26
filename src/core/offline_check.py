import os,sys,tempfile
from pathlib import Path
import numpy as np
import torch
from inference.export import export_evaluation
from training.data.base import load_bundle
from training.data.archive import inspect_npz,resolve_pairs
from inference.inputs import load_inputs
from ui.save_run_dialog import location,Folder
from ui.main_window import MainWindow
from ui.collect_workflow_plan import collect_workflow_plan
from training import artifacts
from training.trainer import run_training
from training.preflight import validate
from inference.predictor import Predictor
from PySide6.QtWidgets import QApplication
from copy import deepcopy
def verify(mnist=None):
    app=QApplication.instance()
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        os.environ['QUANTSTUDIO_HOME']=tmp
        w=MainWindow()
        w.show()
        f=Folder(w,'')
        f.field.setText('MNIST/example')
        assert not f.target.exists()
        f.accept()
        assert f.target.is_dir()
        for path in ('../outside','NUL','bad.','test '):
            try:location(root,path)
            except ValueError:pass
            else:raise AssertionError(path)
        print('Directory checks OK')
        from training.data.series import windows,restore
        from training.data.numpy_adapter import transform
        from inference.inputs import preprocess
        dates=np.datetime64('2000-01-01')+np.arange(240)
        price=np.arange(240,dtype=float)+10
        features=np.c_[price,price%13]
        for finance in (False,True):
            arrays=windows(dates,features,price,20,[5,10] if finance else [1],[70,15,15],finance,2)
            file=root/'series.npz'
            np.savez(file,**arrays)
            task='multioutput_regression' if finance else 'forecasting'
            config=dict(source='numpy',task=task,x_paths=[str(file)],normalize='none',add_channel_dim=False)
            series=load_bundle(config)
            assert series.train_X.shape[1:]==(2,20)
            assert series.train_y.shape[1:]==((4,) if finance else (1,1))
            assert arrays['origin_train'][-1]+(10 if finance else 1)+2<arrays['origin_val'][0]
            assert arrays['origin_val'][-1]+(10 if finance else 1)+2<arrays['origin_test'][0]
            scaled,_=preprocess(arrays['x_test'],series.meta.normalization,[2,20])
            np.testing.assert_allclose(scaled,series.test_X)
            np.testing.assert_allclose(series.train_X.mean((0,2)),0,atol=1e-5)
            np.testing.assert_allclose(restore(series.test_y,series.meta.series),arrays['y_test'],atol=1e-4)
        for shape in ((6,1,1),(6,3,1),(6,1,3),(6,3,2)):
            _,labels,_=transform(np.zeros((6,2,20)),np.zeros(shape),dict(task='forecasting'))
            assert labels.shape==shape
        raw=root/'gap.npz'
        np.savez(raw,x=features,y=price)
        b0=load_bundle(dict(source='numpy',task='regression',x_paths=[raw],split_mode='temporal',
                           split_train=.7,split_val=.15,split_test=.15,temporal_gap=10))
        a,b,c=b0.meta.split['indices']
        assert a[-1]+11==b[0] and b[-1]+11==c[0]
        print('Window splits, scaling, gap and forecast axes OK')
        from training.evaluation import format_confusion_matrix
        matrix=[[3,1],[2,4]]
        en=format_confusion_matrix(matrix,zh=False)
        zh=format_confusion_matrix(matrix,zh=True)
        assert en.isascii() and en.startswith('Actual\\Predicted') and 'Recall' in en and 'Precision' in en
        assert '真\\预' in zh and '召回' in zh and '精确率' in zh
        assert len(set(map(len,en.splitlines())))==1
        assert en.splitlines()[3].split()[1:]==['0.60','0.80','0.70']
        assert '猫' in format_confusion_matrix(matrix,['猫','dog'],zh=False)
        print('Bilingual confusion matrix OK')
        headers={k:((8,11),'float32') for k in ('features_train','targets_train','features_test','targets_test')}
        pairs=resolve_pairs(headers,'features_train','targets_train')
        if pairs.get('test')!=('features_test','targets_test'):
            raise AssertionError('Custom test arrays missing')
        print('Custom NPZ split keys OK')
        x=np.arange(100*784,dtype='uint8').reshape(100,28,28)
        y=np.arange(100)%10
        path=root/'sample.npz'
        np.savez(path,x_test=x[:20],x_train=x,y_test=y[:20],y_train=y)
        for keys in [dict(x='x_train',y='y_test'),dict(x='wrong')]:
            try:resolve_pairs(inspect_npz(path),**keys)
            except ValueError:pass
            else:raise AssertionError()
        w.source_combo.setCurrentIndex(1)
        w.numpy_x_files=[str(path)]
        w.numpy_x_key_input.setText('x_train')
        w.numpy_y_key_input.setText('y_train')
        w.studio.remember.setChecked(True)
        w.studio.apply_template()
        w.epochs_spin.setValue(2)
        p,err=collect_workflow_plan(w)
        assert not err,err
        b=load_bundle(p['data_source'])
        assert b.meta.split['counts']==[90,10,20]
        assert not set(b.meta.split['indices'][0])&set(b.meta.split['indices'][1])
        assert validate(p)==b.meta.fingerprint
        raw=load_inputs([str(path)],b.meta.normalization,b.meta.x_shape,keys={str(path):'x_test'})
        np.testing.assert_equal(raw['X'],b.test_X)
        print('Four-key NPZ and preprocessing OK')
        p['training']['extended_params'].update(lr_decay_rate='0.8',lr_decay_steps='1')
        def run(plan):
            d=artifacts.create_run()
            artifacts.save_run_plan(d,plan)
            run_training(plan,d)
            return d
        parent=run(p)
        child=deepcopy(p)
        child['resume']=dict(enabled=True,run_dir=str(parent),checkpoint='model_last.pt',extra_epochs=2)
        resumed=run(child)
        p['training']['epochs']=4
        full=run(p)
        a,c=[artifacts.load_last_checkpoint(d) for d in (resumed,full)]
        for k,v in a['model_state_dict'].items():torch.testing.assert_close(v,c['model_state_dict'][k],rtol=0,atol=0)
        assert a['scheduler']==c['scheduler']
        assert Predictor(resumed).evaluate_split()['n']==20
        print('Exact continuation and re-evaluation OK')
        if mnist:
            p['data_source'].update(x_paths=[mnist],max_samples=0)
            data=load_bundle(p['data_source'])
            print('MNIST',data.meta.split['counts'])
            assert data.meta.split['counts']==[54000,6000,10000]
        model=Predictor(full)
        assert len(model.predict(raw['X'])['pred'])==20
        assert export_evaluation(model,model.evaluate_split())[0].exists()
        w.studio.list.setCurrentRow(1)
        w.studio.preset.setCurrentIndex(0)
        w.source_combo.setCurrentIndex(4)
        w.studio.apply_template()
        reg,errors=collect_workflow_plan(w)
        assert not errors,errors
        csv=root/'sample.csv'
        cols=list('abcdefgh')
        np.savetxt(csv,np.random.default_rng(42).normal(size=(100,9)),delimiter=',',header=','.join(cols+['y']),comments='')
        reg['data_source']=dict(source='csv',task='regression',file_paths=[str(csv)],input_columns=cols,label_column='y',remember=True)
        reg['training']['epochs']=2
        validate(reg)
        model=Predictor(run(reg))
        report=model.evaluate_split()
        assert report['n']>0
        assert export_evaluation(model,report)[0].exists()
        print('CSV regression and exports OK')
        w.hide()
