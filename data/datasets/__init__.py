# encoding: utf-8
"""
@author:  liaoxingyu
@contact: sherlockliao01@gmail.com
"""
# from .cuhk03 import CUHK03
from .dukemtmcreid import DukeMTMCreID
from .market1501 import Market1501
from .msmt17 import MSMT17
from .cuhk03 import CUHK03
from .cuhksysu import CUHKSYSU
from .veri import VeRi
from .msmt17_cuhk03_market1501 import MSMT17CUHK03Market1501
from .msmt17_cuhksysu_cuhk03_market1501 import MSMT17_CUHKSYSU_CUHK03_Market1501
from .dataset_loader import ImageDataset
# from .market1501_cuhksysu_cuhk03_msmt17 import Market1501_CUHKSYSU_CUHK03_MSMT17  # Alias for the same combined dataset
from .msmt17_cuhksysu_market1501_cuhk03 import MSMT17_CUHKSYSU_Market1501_CUHK03
__factory = {
    'market1501': Market1501,
    'cuhk03': CUHK03,
    'cuhksysu': CUHKSYSU,
    'dukemtmc': DukeMTMCreID,
    'msmt17': MSMT17,
    'veri': VeRi,
    'msmt17_cuhk03_market1501': MSMT17CUHK03Market1501,
    'msmt17_cuhksysu_cuhk03_market1501': MSMT17_CUHKSYSU_CUHK03_Market1501,
    # 'market1501_cuhksysu_cuhk03_msmt17': Market1501_CUHKSYSU_CUHK03_MSMT17,  # Alias for the same combined dataset
    'msmt17_cuhksysu_market1501_cuhk03': MSMT17_CUHKSYSU_Market1501_CUHK03,
}


def get_names():
    return __factory.keys()


def init_dataset(name, *args, **kwargs):
    if name not in __factory.keys():
        raise KeyError("Unknown datasets: {}".format(name))
    return __factory[name](*args, **kwargs)