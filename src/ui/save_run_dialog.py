from pathlib import Path
import os,shutil,hashlib,uuid
from PySide6.QtWidgets import QDialog,QFileDialog,QLabel,QLineEdit,QPushButton,QVBoxLayout,QHBoxLayout
from core import paths


def location(base,value):
    raw=value
    if not raw.strip() or raw.endswith((' ','.')):raise ValueError()
    p=Path(raw).expanduser()
    if not p.is_absolute() and (p.drive or p.root):raise ValueError()
    for part in p.parts:
        if part==p.anchor:continue
        if part=='..' or part.endswith((' ','.')) or Path(part).is_reserved() or any(c in part for c in '<>:"|?*'):
            raise ValueError()
    dest=(Path(base)/p).resolve()
    if not p.is_absolute() and not dest.is_relative_to(Path(base).resolve()):raise ValueError()
    if dest.exists() and not dest.is_dir():raise ValueError()
    return dest


def unique(root,name):
    candidate=root/name
    i=1
    while candidate.exists():
        i+=1
        candidate=root/f'{name}_{i}'
    return candidate


class Folder(QDialog):
    def __init__(self,parent,start,run=None):
        super().__init__(parent)
        self.run=Path(run).resolve() if run else None
        self.base=paths.get_runs_root()
        self.target=None
        zh=parent.studio.zh
        self.t=lambda en,cn:cn if zh else en
        self.setWindowTitle(self.t('Save training run','保存训练结果') if run else self.t('Select save folder','选择保存目录'))
        self.setMinimumWidth(560)
        form=QVBoxLayout(self)
        self.parent_label=QLabel()
        self.parent_label.setWordWrap(True)
        form.addWidget(self.parent_label)
        row=QHBoxLayout()
        self.field=QLineEdit()
        self.field.setPlaceholderText(self.t('Folder name or absolute path','目录名称或绝对路径'))
        browse=QPushButton(self.t('Browse…','浏览…'))
        browse.setAutoDefault(False)
        browse.clicked.connect(self.browse)
        row.addWidget(self.field)
        row.addWidget(browse)
        form.addLayout(row)
        self.preview=QLabel()
        self.preview.setWordWrap(True)
        form.addWidget(self.preview)
        buttons=QHBoxLayout()
        buttons.addStretch()
        cancel=QPushButton(self.t('Keep current location','保留原位置') if run else self.t('Cancel','取消'))
        cancel.clicked.connect(self.reject)
        self.ok=QPushButton()
        self.ok.setObjectName('primary')
        self.ok.setDefault(True)
        self.ok.clicked.connect(self.accept)
        buttons.addWidget(cancel)
        buttons.addWidget(self.ok)
        form.addLayout(buttons)
        if start:
            p=Path(start)
            if p.is_absolute() and p.is_dir():self.base=p
            else:self.field.setText(start)
        self.field.textChanged.connect(self.update_path)
        self.update_path()

    def browse(self):
        choice=QFileDialog.getExistingDirectory(self,self.t('Parent folder','上级目录'),str(self.base))
        if choice:
            self.base=Path(choice)
            self.field.clear()
            self.update_path()

    def update_path(self):
        self.parent_label.setText(self.t('Parent folder    ','上级目录    ')+str(self.base))
        try:
            root=location(self.base,self.field.text()) if self.field.text() else self.base.resolve()
            if self.run and root.is_relative_to(self.run):raise ValueError()
            final=unique(root,self.run.name) if self.run and root!=self.run.parent else self.run or root
            self.target=root
            self.preview.setText(self.t('Destination    ','最终位置    ')+str(final))
            self.ok.setText(self.t('Select','选择') if root.exists() else self.t('Create & Select','创建并选择'))
            self.ok.setEnabled(True)
        except (OSError,ValueError,RuntimeError):
            self.preview.setText(self.t('Choose a valid folder.','请输入有效的文件夹路径。'))
            self.ok.setEnabled(False)

    def accept(self):
        self.update_path()
        if not self.ok.isEnabled():return
        try:self.target.mkdir(parents=True,exist_ok=True)
        except OSError:
            self.preview.setText(self.t('Cannot create folder. Check permissions and available space.','创建失败，请检查权限及磁盘空间。'))
            return
        super().accept()


def choose_directory(parent,start=''):
    dlg=Folder(parent,start)
    return str(dlg.target) if dlg.exec()==QDialog.Accepted else None


def manifest(root):
    result={}
    for path in root.rglob('*'):
        if path.is_file():
            with path.open('rb') as f:result[path.relative_to(root)]=hashlib.file_digest(f,'sha256').digest()
    return result


def ask_and_move_run(window,run_dir,default_dir):
    run=Path(run_dir).resolve()
    dlg=Folder(window,default_dir,run)
    if dlg.exec()!=QDialog.Accepted or dlg.target==run.parent:
        return run,dlg.t('Run retained at original location.','运行保留在原位置。')
    root=dlg.target
    target=unique(root,run.name)
    try:
        if root.stat().st_dev==run.stat().st_dev:
            run.rename(target)
        else:
            tmp=root/('.pending-'+uuid.uuid4().hex)
            shutil.copytree(run,tmp)
            if manifest(tmp)!=manifest(run):raise OSError()
            tmp.rename(target)
            # Retain the original on separate volumes for recovery.
            paths.register_runs_root(root)
            return target,dlg.t('Verified copy saved. Original retained.','已验证副本，原始运行保留。')
    except OSError:
        return run,dlg.t('Save failed. Original retained.','保存失败，原始运行保留。')
    paths.register_runs_root(root)
    return target,dlg.t('Training run saved.','训练结果已保存。')