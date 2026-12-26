import math
from PySide6.QtCore import QPointF,QRectF,Qt
from PySide6.QtGui import QPen,QColor,QPainterPath
from core.defaults import EXTRA

CUSTOM={'CrossEntropyLoss','L1Loss','MSELoss','Input','Output','Linear','Flatten','Conv1d','Conv2d','LSTM','MultiheadAttention',
        'ReLU','Sigmoid','Softmax','MaxPool1d','MaxPool2d','AdaptiveAvgPool1d','AdaptiveAvgPool2d'}

def draw(p,r,n):
    p.save()
    p.translate(r.center())
    p.scale(min(r.width()/190,r.height()/95),min(r.width()/190,r.height()/95))
    blue='#215cc5'
    mint='#008775'
    def pen(c=blue,w=1.6):
        p.setPen(QPen(QColor(c),w))
    def line(x,y,a,b):
        p.drawLine(QPointF(x,y),QPointF(a,b))
    def rect(x,y,a,b,c='#e1ecff'):
        p.setBrush(QColor(c))
        p.drawRoundedRect(QRectF(x,y,a,b),3,3)
    def grid(x,y,k,size):
        for i in range(k):
            for j in range(k):
                rect(x+size*i,y+size*j,size-2,size-2,'#8db6ff' if (i+j)%3 else '#d8eaff')
    pen()
    if n.endswith('Loss'):
        pen(mint,2)
        p.setBrush(Qt.NoBrush)
        path=QPainterPath()
        for i in range(-65,66):
            v=34-abs(i) if n=='L1Loss' else 34-i*i/60
            if n== 'CrossEntropyLoss':v=32-27*math.log(132/(i+70))
            if i==-65:path.moveTo(i,v)
            else:path.lineTo(i,v)
        p.drawPath(path)
        pen()
        line(-70,35,70,35)
    elif n=='Linear':
        for y in range(-36,37,18):
            for b in (-28,0,28):
                pen('#9ebce5',1)
                line(-55,y,55,b)
                pen()
                p.setBrush(QColor('white'))
                p.drawEllipse(QPointF(-55,y),6,6)
                p.setBrush(QColor(blue))
                p.drawEllipse(QPointF(55,b),7,7)
    elif n in ('Conv2d','Conv1d','Input','Flatten') or 'Pool' in n:
        if n=='Input':grid(-38,-38,5,15)
        else:
            grid(-84,-34,5,14)
            if n=='Flatten':
                for i in range(10):rect(48,-39+i*8,22,6)
            elif 'Pool' in n:grid(35,-21,2,22)
            else:
                for i in range(3):rect(24+8*i,-30+6*i,45,46)
            pen(mint,2)
            line(-38,-21,32,-21)
            line(-38,6,32,20)
            p.setBrush(Qt.NoBrush)
            p.drawRect(QRectF(-66,-21,28,28))
    elif n in ('RNN','GRU','LSTM','ResidualBlock2d','TransformerEncoderLayer','MultiheadAttention'):
        line(-82,0,82,0)
        for x in (-65,-15,35):
            rect(x,-14,31,28)
            if n in ('RNN','GRU','LSTM'):
                p.drawArc(QRectF(x,-35,31,30),0,180*16)
        pen(mint,2)
        if n=='ResidualBlock2d':
            line(-77,0,-77,-32);line(-77,-32,77,-32);line(77,-32,77,0)
        elif 'head' in n or 'Transformer' in n:
            for x in (-50,0,50):line(0,-38,x,-14);line(x,14,0,38)
    elif n=='Output' or n in ('Dropout1d','GroupNorm'):
        for i,h in enumerate([20,34,14,65,21]):
            rect(-66+i*28,33-h,16,h,blue if i==3 else '#b3cdfb')
    else:
        pen('#b1c6df')
        line(-84,0,84,0);line(0,-41,0,41)
        pen(blue,2.7)
        path=QPainterPath()
        for i in range(-80,81):
            x=i/22
            y={'Sigmoid':1/(1+math.exp(-x)),'Tanh':math.tanh(x),
               'ELU':math.expm1(x) if x<0 else x,'GELU':x*.5*(1+math.erf(x/2**.5)),
               'SiLU':x/(1+math.exp(-x)),'Softmax':1/(1+math.exp(-x))}.get(n,max(0,x) if n=='ReLU' else max(.15*x,x))
            pt=QPointF(i,-y*(32 if n in ('Tanh','Sigmoid','Softmax') else 10))
            if i==-80:path.moveTo(pt)
            else:path.lineTo(pt)
        p.setBrush(Qt.NoBrush)
        p.drawPath(path)
    p.restore()