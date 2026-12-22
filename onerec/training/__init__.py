"""OneRec 各版本共用的训练框架。仅两个已声明的版本引用点：checkpoint.py 的模型注册中心与 supervised.py 对 V2 专家偏置更新钩子的调用，其余文件不得依赖版本层。"""
