from PySide6.QtWidgets import QWidget
from PySide6.QtGui import QPainter,QPen,QColor,QFont
from PySide6.QtCore import QRectF,Qt
from ui.diagram import draw
from core.tasks import template


class Pipeline(QWidget):
    """Compact overview of the currently proposed template."""
    def __init__(self,studio):
        super().__init__()
        self.studio=studio
        self.setMinimumHeight(122)
        self.setMaximumHeight(175)
        self.setMinimumWidth(280)

    def paintEvent(self,event):
        s=self.studio
        p=QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        layers=template(s.preset.currentIndex(),s.task,s.loss.currentText(),s.size.value(),s.inputs.value(),s.probability.isChecked())
        names=[m.name for m in layers if m.name not in ('CrossEntropyLoss','L1Loss','MSELoss')]
        box=QRectF(self.rect())
        p.setPen(Qt.NoPen)
        p.setBrush(QColor('#eff5ff'))
        p.drawRoundedRect(box,10,10)
        dx=(self.width()-24)/len(names)
        y=self.height()*.48
        p.setPen(QPen(QColor('#aac2ec'),1.8))
        p.drawLine(18,int(y),self.width()-18,int(y))
        for i,n in enumerate(names):
            x=12+(i+.5)*dx
            r=QRectF(x-dx*.43,y-33,dx*.86,66)
            p.setBrush(QColor('white'))
            p.setPen(QPen(QColor('#d2e0f6')))
            p.drawRoundedRect(r,8,8)
            draw(p,r.adjusted(6,5,-6,-5),n)
            p.setPen(QColor('#244675'))
            p.setFont(QFont('Segoe UI',9))
            text=n.replace('TransformerEncoderLayer','Encoder').replace('AdaptiveAvgPool1d','AvgPool').replace('ResidualBlock2d','Residual').replace('AdaptiveAvgPool2d','AvgPool')
            p.drawText(QRectF(x-dx*.5,y+35,dx,22),Qt.AlignCenter,p.fontMetrics().elidedText(text,Qt.ElideRight,int(dx)-2))
        p.end()