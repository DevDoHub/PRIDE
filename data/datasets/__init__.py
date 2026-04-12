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
from .msmt17full_cuhksysu_cuhk03full_market1501 import MSMT17Full_CUHKSYSU_CUHK03Full_Market1501
from .msmt17_market1501_cuhksysu_cuhk03 import MSMT17_Market1501_CUHKSYSU_CUHK03
from .msmt17_market1501_cuhksysu_cuhk03_full import MSMT17_Market1501_CUHKSYSU_CUHK03_Full
from .market1501_cuhk03_cuhksysu_msmt17 import Market1501_CUHK03_CUHKSYSU_MSMT17
from .dataset_loader import ImageDataset

__factory = {
    'market1501': Market1501,
    'cuhk03': CUHK03,
    'cuhksysu': CUHKSYSU,
    'dukemtmc': DukeMTMCreID,
    'msmt17': MSMT17,
    'veri': VeRi,
    'msmt17_cuhk03_market1501': MSMT17CUHK03Market1501,
    'msmt17_cuhksysu_cuhk03_market1501': MSMT17_CUHKSYSU_CUHK03_Market1501,
    'msmt17full_cuhksysu_cuhk03full_market1501': MSMT17Full_CUHKSYSU_CUHK03Full_Market1501,
    'msmt17_market1501_cuhksysu_cuhk03': MSMT17_Market1501_CUHKSYSU_CUHK03,
    'msmt17_market1501_cuhksysu_cuhk03_full': MSMT17_Market1501_CUHKSYSU_CUHK03_Full,

}


def get_names():
    return __factory.keys()


def init_dataset(name, *args, **kwargs):
    if name not in __factory.keys():
        raise KeyError("Unknown datasets: {}".format(name))
    return __factory[name](*args, **kwargs)