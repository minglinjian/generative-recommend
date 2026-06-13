"""损坏权重应在读取输入或写出结果前失败，命令行保留加载异常。"""
import importlib
import sys

import pytest
import torch

from hstu.data.events import ItemIndex


@pytest.mark.parametrize('module_name', ['rqvae.export', 'rqkmeans.export', 'hstu.retrieval.export'])
@pytest.mark.parametrize('damage', ['empty', 'broken', 'not_dict', 'bad_config'])
def test_invalid_checkpoint_stops_export(tmp_path, monkeypatch, module_name, damage):
    module = importlib.import_module(module_name)
    checkpoint = tmp_path / 'bad.pt'
    if damage == 'empty':
        checkpoint.write_bytes(b'')
    elif damage == 'broken':
        checkpoint.write_bytes(b'broken checkpoint')
    elif damage == 'not_dict':
        torch.save([], checkpoint)
    else:
        index = ItemIndex([10, 20])
        torch.save(dict(version=1, algorithm='balanced_rqkmeans', model_type='hstu_retrieval',
                        item_ids=index.item_ids, item_fingerprint=index.fingerprint,
                        model_config=None), checkpoint)
    # 无法解码的文件由公共加载器报告。配置类型错误由模型构造或字段访问直接抛出。
    error = TypeError if damage == 'bad_config' else ValueError
    source_flag = '--requests' if module_name == 'hstu.retrieval.export' else '--data'
    monkeypatch.setattr(sys, 'argv', [module_name, '--checkpoint', str(checkpoint),
                                     source_flag, str(tmp_path / 'unused.txt'),
                                     '--output-dir', str(tmp_path / 'output')])
    with pytest.raises(error):
        module.main()
    assert not (tmp_path / 'output').exists()
