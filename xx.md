当前代码写的是每个专家都有公共的conv，但BN不一样，我想的一层二层每个是conv，bn等也不一样，每个专家都独立出来，在训练阶段能更好的捕获差异，然后引入对抗，教会agg不考虑差异，这样就提高了泛化，推理的时候只用agg，这样的想法现阶段应该也没有其他人做过，这个想法跟现在的代码可能不太搭配，可以大修改，我还没想好怎么教agg，大致想法这样




# 当前架构: 共享conv + 独立BN
model = ResNet(last_stride=1, block=Bottleneck, layers=[3,4,6,3], adapter_layers=[], adapter_rank=4)

## 当前架构 vs 我的提议

```
当前 META 架构 (共享conv, 独立BN):
                    Expert1    Expert2    Expert3    Agg(ids=4)
                    ─────────────────────────────────────────
conv1 (7x7)      │    ←── 共享1份conv ──→            │
bn1              │  bn11      bn12      bn13      bn14│
                  ─────────────────────────────────────
layer1 (3 blocks) │    ←── 共享conv ──→                │
                  │  bn*1      bn*2      bn*3      bn*4│
                  ─────────────────────────────────────
layer2 (4 blocks) │    ←── 共享conv ──→                │
                  │  bn*1      bn*2      bn*3      bn*4│
                  ═════════════════════════════════════
layer3 (6 blocks) │    ←── 共享conv ──→      │ base_agg.layer3 (独立)
                  │  bn*1      bn*2      bn*3│
layer4 (3 blocks) │    ←── 共享conv ──→      │ base_agg.layer4 (独立,IN)
                  │  bn*1      bn*2      bn*3│

我的提议 (layer1-2独立conv+BN):
                    Expert1    Expert2    Expert3    Agg(ids=4)
                    ───────────────────────────────────────────
conv1 (7x7)      │    ←── 共享1份conv ──→              │
bn1              │  bn11      bn12      bn13      bn14  │
                  ───────────────────────────────────────
layer1 (3 blocks) │  独立conv1  独立conv2  独立conv3    共享conv?│
                  │  独立bn      独立bn      独立bn      独立bn  │
                  ───────────────────────────────────────
layer2 (4 blocks) │  独立conv1  独立conv2  独立conv3    共享conv?│
                  │  独立bn      独立bn      独立bn      独立bn  │
                  ═══════════════════════════════════════
layer3-4          │  （同上不变）                               │
```
