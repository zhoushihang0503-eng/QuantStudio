"""Per-epoch CPU timings. No tensor or graph is retained by the recorder."""
from time import perf_counter
import numpy as np
import torch


class Profile:
    def __init__(self):
        self.rows = []
        self.last = perf_counter()

    def add(self, loaded, forward, loss, backward, step, end):
        self.rows.append((loaded-self.last, forward-loaded, loss-forward,
                          backward-loss, step-backward, end-step, end-self.last))
        self.last = end

    def summary(self, optimizer, total):
        if not self.rows:
            return {}
        t = np.asarray(self.rows)*1000
        steady = t[1:-1] if len(t)>4 else t
        names = ('load','forward','loss','backward','optimizer','metrics','batch')
        result = {k+'_ms':round(float(v),5) for k,v in zip(names,np.median(steady,axis=0))}
        result.update(batch_p95_ms=float(np.percentile(steady[:,-1],95)),
                      first_ms=float(t[0,-1]),last_ms=float(t[-1,-1]),
                      samples_s=1000*total/max(float(t[:,-1].sum()),1e-8),
                      batches=len(t),samples=total,threads=torch.get_num_threads())
        start=perf_counter()
        # Integer bits stay observable even with CPU denormal flushing enabled.
        for key in ('exp_avg','exp_avg_sq'):
            count=size=0
            for state in optimizer.state.values():
                a=state.get(key)
                if a is None or a.dtype!=torch.float32 or a.device.type!='cpu':
                    continue
                bits=a.detach().numpy().view(np.uint32)&0x7fffffff
                count+=int(np.count_nonzero((bits>0)&(bits<0x800000)))
                size+=a.numel()
            result[key+'_subnormal']=count
            result[key+'_elements']=size
        result['scan_ms']=(perf_counter()-start)*1000
        return result
