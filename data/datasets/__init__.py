# encoding: utf-8
"""
@author:  liaoxingyu
@contact: sherlockliao01@gmail.com
"""
# from .cuhk03 import CUHK03
from data.datasets.msmt17_cuhksysu_cuhk03_market1501_full import MSMT17_CUHKSYSU_CUHK03_All_Market1501

from .dukemtmcreid import DukeMTMCreID
from .market1501 import Market1501
from .msmt17 import MSMT17
from .cuhk03 import CUHK03
from .cuhk02 import CUHK02
from .cuhksysu import CUHKSYSU
from .cuhk02_sysu_cuhk03_market1501_all import CUHK02_SYSU_CUHK03_Market1501_All
from .veri import VeRi
from .msmt17_cuhk03_market1501 import MSMT17CUHK03Market1501
from .msmt17_cuhksysu_cuhk03_market1501 import MSMT17_CUHKSYSU_CUHK03_Market1501
from .dataset_loader import ImageDataset
from .prid2011 import PRID2011
from .viper import VIPeR

__factory = {
    'market1501': Market1501,
    'cuhk03': CUHK03,
    'cuhk02': CUHK02,
    'cuhksysu': CUHKSYSU,
    'cuhk02_sysu_cuhk03_market1501_all': CUHK02_SYSU_CUHK03_Market1501_All,
    'dukemtmc': DukeMTMCreID,
    'msmt17': MSMT17,
    'veri': VeRi,
    'msmt17_cuhk03_market1501': MSMT17CUHK03Market1501,
    'msmt17_cuhksysu_cuhk03_market1501': MSMT17_CUHKSYSU_CUHK03_Market1501,
    'msmt17_cuhksysu_cuhk03_market1501_full': MSMT17_CUHKSYSU_CUHK03_All_Market1501,
    'prid2011': PRID2011,
    'viper': VIPeR,
}


def get_names():
    return __factory.keys()


def init_dataset(name, *args, **kwargs):
    if name not in __factory.keys():
        raise KeyError("Unknown datasets: {}".format(name))
    return __factory[name](*args, **kwargs)
