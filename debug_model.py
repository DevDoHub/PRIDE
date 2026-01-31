import torch


checkpoint = torch.load("/root/reid-strong-baseline/duke_resnet50_model_120_rank1_864.pth")
print(type(checkpoint))

print(len(checkpoint.keys()))

