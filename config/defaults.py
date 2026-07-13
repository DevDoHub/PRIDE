from yacs.config import CfgNode as CN

# -----------------------------------------------------------------------------
# Convention about Training / Test specific parameters
# -----------------------------------------------------------------------------
# Whenever an argument can be either used for training or for testing, the
# corresponding name will be post-fixed by a _TRAIN for a training parameter,
# or _TEST for a test-specific parameter.
# For example, the number of images during training will be
# IMAGES_PER_BATCH_TRAIN, while the number of images for testing will be
# IMAGES_PER_BATCH_TEST

# -----------------------------------------------------------------------------
# Config definition
# -----------------------------------------------------------------------------

_C = CN()

_C.MODEL = CN()
# Using cuda or cpu for training
_C.MODEL.DEVICE = "cuda"
# ID number of GPU
_C.MODEL.DEVICE_ID = '0'
# Name of backbone
_C.MODEL.NAME = 'resnet50'
# Last stride of backbone
_C.MODEL.LAST_STRIDE = 1
# Path to pretrained model of backbone
_C.MODEL.PRETRAIN_PATH = ''
# Use ImageNet pretrained model to initialize backbone or use self trained model to initialize the whole model
# Options: 'imagenet' or 'self'
_C.MODEL.PRETRAIN_CHOICE = 'imagenet'
# If train with BNNeck, options: 'bnneck' or 'no'
_C.MODEL.NECK = 'bnneck'
# If train loss include center loss, options: 'yes' or 'no'. Loss with center loss has different optimizer configuration
_C.MODEL.IF_WITH_CENTER = 'no'
# The loss type of metric loss
# options:['triplet'](without center loss) or ['center','triplet_center'](with center loss)
_C.MODEL.METRIC_LOSS_TYPE = 'triplet'
# For example, if loss type is cross entropy loss + triplet loss + center loss
# the setting should be: _C.MODEL.METRIC_LOSS_TYPE = 'triplet_center' and _C.MODEL.IF_WITH_CENTER = 'yes'

# If train with label smooth, options: 'on', 'off'
_C.MODEL.IF_LABELSMOOTH = 'on'

# Number of expert networks for META
_C.MODEL.NUM_EXPERTS = 3
# Number of domains for multi-domain training
_C.MODEL.NUM_DOMAINS = 2
# Architecture version: 'v1' (META multi-expert) or 'v2' (DRD)
_C.MODEL.ARCHITECTURE = 'v1'
# V2 DRD: hidden dimension of domain adapter MLP
_C.MODEL.ADAPTER_DIM = 512
# V2 DCH: add InstanceNorm after BN in layer4 for domain-invariance
_C.MODEL.USE_IN_LAYER4 = False
# V2 DCH: IN mode for layer4 ('none', 'post'=BN+IN, 'replace'=pure IN like META)
_C.MODEL.IN_LAYER4_MODE = 'none'
# DIDN: gate network hidden dimension
_C.MODEL.DIDN_GATE_HIDDEN = 128
_C.MODEL.ETA2_STATS_DIR = ''   # η² 先验统计量目录, 空字符串=不启用
_C.MODEL.ETA_GATE_ENABLED = True
_C.MODEL.SUBSPACE_RANK = 8
_C.MODEL.CONDITIONAL_SUBSPACE_RANK = 32
_C.MODEL.CONDITIONAL_HIDDEN_DIM = 256
_C.MODEL.CONDITIONAL_MAX_RESIDUAL_RATIO = 0.20
_C.MODEL.COUNTERFACTUAL_STYLE_STRENGTH = 0.80
_C.MODEL.COUNTERFACTUAL_STYLE_LEVELS = 2
_C.MODEL.FOURIER_BETA = 0.08
_C.MODEL.FOURIER_TARGET_RAW_SHIFT = 0.15
_C.MODEL.FOURIER_CALIBRATION_SAMPLES = 64


# -----------------------------------------------------------------------------
# INPUT
# -----------------------------------------------------------------------------
_C.INPUT = CN()
# Size of the image during training
_C.INPUT.SIZE_TRAIN = [384, 128]
# Size of the image during test
_C.INPUT.SIZE_TEST = [384, 128]
# Random probability for image horizontal flip
_C.INPUT.PROB = 0.5
# Random probability for random erasing
_C.INPUT.RE_PROB = 0.5
# Values to be used for image normalization
_C.INPUT.PIXEL_MEAN = [0.485, 0.456, 0.406]
# Values to be used for image normalization
_C.INPUT.PIXEL_STD = [0.229, 0.224, 0.225]
# Value of padding size
_C.INPUT.PADDING = 10
# Color Jitter augmentation (META uses this)
_C.INPUT.CJ_ENABLED = False
_C.INPUT.CJ_PROB = 0.5
_C.INPUT.CJ_BRIGHTNESS = 0.15
_C.INPUT.CJ_CONTRAST = 0.1
_C.INPUT.CJ_SATURATION = 0.0
_C.INPUT.CJ_HUE = 0.0

# -----------------------------------------------------------------------------
# Dataset
# -----------------------------------------------------------------------------
_C.DATASETS = CN()
# List of the dataset names for training, as present in paths_catalog.py
_C.DATASETS.NAMES = ('market1501')
# Root directory where datasets should be used (and downloaded if not found)
_C.DATASETS.ROOT_DIR = ('./data')
# Number of domains in the dataset (for multi-domain training)
_C.DATASETS.NUM_DOMAINS = 2

# -----------------------------------------------------------------------------
# DataLoader
# -----------------------------------------------------------------------------
_C.DATALOADER = CN()
# Number of data loading threads
_C.DATALOADER.NUM_WORKERS = 8
# Sampler for data loading
_C.DATALOADER.SAMPLER = 'softmax'
# Number of instance for one batch
_C.DATALOADER.NUM_INSTANCE = 16

# ---------------------------------------------------------------------------- #
# Solver
# ---------------------------------------------------------------------------- #
_C.SOLVER = CN()
# Name of optimizer
_C.SOLVER.OPTIMIZER_NAME = "Adam"
# Number of max epoches
_C.SOLVER.MAX_EPOCHS = 50
# Base learning rate
_C.SOLVER.BASE_LR = 3e-4
# Factor of learning bias
_C.SOLVER.BIAS_LR_FACTOR = 2
# Momentum
_C.SOLVER.MOMENTUM = 0.9
# Nesterov momentum for SGD
_C.SOLVER.NESTEROV = True
# Learning rate scheduler type: 'WarmupMultiStepLR' or 'CosineAnnealingLR'
_C.SOLVER.LR_SCHEDULER = 'WarmupMultiStepLR'
# Minimum learning rate for CosineAnnealingLR
_C.SOLVER.ETA_MIN_LR = 0.00004
# Margin of triplet loss
_C.SOLVER.MARGIN = 0.3
# Margin of cluster ;pss
_C.SOLVER.CLUSTER_MARGIN = 0.3
# Learning rate of SGD to learn the centers of center loss
_C.SOLVER.CENTER_LR = 0.5
# Balanced weight of center loss
_C.SOLVER.CENTER_LOSS_WEIGHT = 0.0005
_C.SOLVER.DISABLE_CENTER_LOSS = False

# META-specific loss weights
_C.SOLVER.META_LOSS_WEIGHT = 0.5
_C.SOLVER.EMD_LOSS_WEIGHT = 0.1

# V2 DRD: Residual regularization weight (λ * Σ||r_k||²)
_C.SOLVER.RESIDUAL_REG_WEIGHT = 0.1
# V2 DRD: Domain expert classification/triplet loss weight
_C.SOLVER.EXPERT_LOSS_WEIGHT = 1.0

# V2_DCH+ Circle Loss parameters
_C.SOLVER.CIRCLE_SCALE = 64
_C.SOLVER.CIRCLE_MARGIN = 0.25
# V2_DCH+ Circle Loss weight (scale down to match triplet-level gradient magnitude)
_C.SOLVER.CIRCLE_LOSS_WEIGHT = 0.1
# V2_DCH+ Metric Dropout rate (applied to features before metric loss only)
_C.SOLVER.METRIC_DROP_RATE = 0.1
# V2_DCH+ Cross-domain circle loss weight
_C.SOLVER.CROSS_DOMAIN_WEIGHT = 0.5
# DIDN: adversarial domain loss weight
_C.SOLVER.DIDN_ADV_WEIGHT = 1.0
# DIDN: gate_net/domain_clf learning rate multiplier (relative to BASE_LR)
_C.SOLVER.DIDN_LR_FACTOR = 10.0
# XAI orthogonal domain-subspace loss weights
_C.SOLVER.SUBSPACE_CAPTURE_WEIGHT = 0.2
_C.SOLVER.SUBSPACE_REMOVE_WEIGHT = 1.0
_C.SOLVER.SUBSPACE_RELATION_WEIGHT = 0.5
_C.SOLVER.SUBSPACE_ANCHOR_WEIGHT = 0.1
_C.SOLVER.SUBSPACE_BASIS_LR = 5e-4
_C.SOLVER.SUBSPACE_DOMAIN_LR = 1e-3
_C.SOLVER.CONDITIONAL_CAPTURE_WEIGHT = 0.1
_C.SOLVER.CONDITIONAL_CONFUSION_WEIGHT = 0.5
_C.SOLVER.CONDITIONAL_COV_WEIGHT = 10.0
_C.SOLVER.CONDITIONAL_CORAL_WEIGHT = 0.1
_C.SOLVER.CONDITIONAL_RELATION_WEIGHT = 50.0
_C.SOLVER.CONDITIONAL_COSINE_WEIGHT = 5.0
_C.SOLVER.CONDITIONAL_COMPACT_WEIGHT = 0.0
_C.SOLVER.CONDITIONAL_GENERATOR_LR = 5e-5
_C.SOLVER.CONDITIONAL_PROBE_LR = 5e-4
_C.SOLVER.CONDITIONAL_PROBE_STEPS = 1
_C.SOLVER.CONDITIONAL_INTERVENTION_WARMUP_ITERS = 1200
_C.SOLVER.CF_REID_WEIGHT = 0.5
_C.SOLVER.CF_CONSISTENCY_WEIGHT = 10.0
_C.SOLVER.CF_STYLE_WEIGHT = 0.5
_C.SOLVER.CF_DELTA_WEIGHT = 5.0
_C.SOLVER.CF_RELATION_WEIGHT = 20.0
_C.SOLVER.CF_COSINE_WEIGHT = 5.0
_C.SOLVER.CF_GENERATOR_LR = 5e-5
_C.SOLVER.CF_WARMUP_ITERS = 1200
# layer4 conv 权重 LR 倍率 (< 1 可防止漂移, 如 0.02 → conv lr = BASE_LR * 0.02)
_C.SOLVER.CONV_LR_FACTOR = 1.0



# ⭐ META Backbone Freeze Warmup ⭐
# 在前 FREEZE_BACKBONE_ITERS 个iteration冻结backbone
# 防止早期训练时backbone被大梯度破坏，让head先学习
_C.SOLVER.FREEZE_BACKBONE_ITERS = 500  # META default: 500

# Mixed Precision Training (PyTorch native AMP)
_C.SOLVER.FP16_ENABLED = False

# Settings of range loss
_C.SOLVER.RANGE_K = 2
_C.SOLVER.RANGE_MARGIN = 0.3
_C.SOLVER.RANGE_ALPHA = 0
_C.SOLVER.RANGE_BETA = 1
_C.SOLVER.RANGE_LOSS_WEIGHT = 1

# Settings of weight decay
_C.SOLVER.WEIGHT_DECAY = 0.0005
_C.SOLVER.WEIGHT_DECAY_BIAS = 0.

# decay rate of learning rate
_C.SOLVER.GAMMA = 0.1
# decay step of learning rate
_C.SOLVER.STEPS = (30, 55)

# warm up factor
_C.SOLVER.WARMUP_FACTOR = 1.0 / 3
# iterations of warm up
_C.SOLVER.WARMUP_ITERS = 500
# method of warm up, option: 'constant','linear'
_C.SOLVER.WARMUP_METHOD = "linear"

# ⭐ META-specific: Learning rate factor for classifier/head layers
# META原始代码: heads 可能需要不同的学习率
_C.SOLVER.HEADS_LR_FACTOR = 1.0

# epoch number of saving checkpoints
_C.SOLVER.CHECKPOINT_PERIOD = 50
# iteration of display training log
_C.SOLVER.LOG_PERIOD = 100
# epoch number of validation
_C.SOLVER.EVAL_PERIOD = 50

# Number of images per batch
# This is global, so if we have 8 GPUs and IMS_PER_BATCH = 16, each GPU will
# see 2 images per batch
_C.SOLVER.IMS_PER_BATCH = 64

# This is global, so if we have 8 GPUs and IMS_PER_BATCH = 16, each GPU will
# see 2 images per batch
_C.TEST = CN()
# Number of images per batch during test
_C.TEST.IMS_PER_BATCH = 128
# If test with re-ranking, options: 'yes','no'
_C.TEST.RE_RANKING = 'no'
# Path to trained model
_C.TEST.WEIGHT = ""
# Which feature of BNNeck to be used for test, before or after BNNneck, options: 'before' or 'after'
_C.TEST.NECK_FEAT = 'after'
# Whether feature is nomalized before test, if yes, it is equivalent to cosine distance
_C.TEST.FEAT_NORM = 'yes'

# ---------------------------------------------------------------------------- #
# Misc options
# ---------------------------------------------------------------------------- #
# Path to checkpoint and saved log of trained model
_C.OUTPUT_DIR = ""

# Random seed for reproducibility
# If None, will generate a random seed based on time and process ID (like META)
# If set to a fixed number (e.g., 1234), training will be fully reproducible
# Note: Setting a fixed seed may slightly reduce training speed
_C.SEED = None

# Benchmark different cudnn algorithms (like META)
# If True: faster training but non-deterministic
# If False: slower but deterministic (required for full reproducibility)
_C.CUDNN_BENCHMARK = True
