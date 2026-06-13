"""RQ-VAE 商品准备入口；与 RQ-KMeans 使用同一商品协议。"""
from common.items.prepare import prepare_items as prepare
from common.items.prepare import prepare_main

if __name__ == '__main__':
    prepare_main()
