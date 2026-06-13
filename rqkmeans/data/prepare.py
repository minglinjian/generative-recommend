"""RQ-KMeans 商品准备入口；可直接复用 RQ-VAE 准备的数据。"""
from common.items.prepare import prepare_items as prepare
from common.items.prepare import prepare_main

if __name__ == '__main__':
    prepare_main()
