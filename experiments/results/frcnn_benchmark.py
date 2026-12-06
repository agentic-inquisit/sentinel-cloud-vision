import time, resource, sys, torch, torchvision
from PIL import Image
import torchvision.transforms.functional as TF
from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights
from torch.utils.flop_counter import FlopCounterMode
print("torch", torch.__version__, "threads", torch.get_num_threads(), "mkldnn", torch.backends.mkldnn.is_available(), "avx2" , torch.backends.cpu.get_cpu_capability())
rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
m = fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT).eval()
rss1 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
P = lambda mod: sum(p.numel() for p in mod.parameters())
print(f"params total {P(m)/1e6:.2f}M | backbone body {P(m.backbone.body)/1e6:.2f}M fpn {P(m.backbone.fpn)/1e6:.2f}M rpn {P(m.rpn)/1e6:.2f}M roi_heads {P(m.roi_heads)/1e6:.2f}M")
print(f"weights fp32 {P(m)*4/2**20:.0f} MiB; RSS after load {rss1:.0f} MiB (python+torch {rss0:.0f})")
img = TF.to_tensor(Image.open(sys.argv[1]).convert("RGB"))
synthetic = torch.rand(3, 800, 1333)
for name, x in [("bean 500x500 -> 800x800", img), ("worst-case 1333x800", synthetic)]:
    with torch.inference_mode():
        fc = FlopCounterMode(display=False)
        with fc: m([x])
        tot = fc.get_total_flops()
        by = fc.get_flop_counts()
        parts = {k: sum(v.values()) for k, v in by.items() if k.count('.') <= 2 and k.startswith('FasterRCNN.') and k.count('.')==1 or k in ('FasterRCNN.backbone.body','FasterRCNN.backbone.fpn')}
        m([x])  # warmup
        ts = []
        for _ in range(3):
            t = time.perf_counter(); m([x]); ts.append(time.perf_counter() - t)
    print(f"\n[{name}] total {tot/1e9:.1f} GFLOP (= {tot/2e9:.1f} GMAC)")
    for k, v in parts.items(): print(f"   {k:<32} {v/1e9:8.1f} GFLOP")
    print(f"   latency s: {', '.join(f'{t:.2f}' for t in ts)}  -> median {sorted(ts)[1]:.2f}s, {tot/sorted(ts)[1]/1e9:.0f} GFLOP/s achieved")
    print(f"   peak RSS so far {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.0f} MiB")
