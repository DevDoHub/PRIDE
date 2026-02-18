# encoding: utf-8
"""
Environment utilities for reproducibility
Adapted from FastReID/META
"""

import logging
import numpy as np
import os
import random
from datetime import datetime
import torch

__all__ = ["seed_all_rng"]


def seed_all_rng(seed=None):
    """
    Set the random seed for the RNG in torch, numpy and python.
    
    Args:
        seed (int): if None, will use a strong random seed (non-reproducible).
                   if set to a fixed number, training will be fully reproducible.
    
    Returns:
        int: the seed value that was used
    """
    if seed is None:
        # Generate random seed based on time and process (like META)
        seed = (
            os.getpid()
            + int(datetime.now().strftime("%S%f"))
            + int.from_bytes(os.urandom(2), "big")
        )
    
    # Set all random seeds
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    return seed
