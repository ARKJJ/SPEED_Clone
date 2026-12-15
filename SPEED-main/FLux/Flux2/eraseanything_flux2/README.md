# EraseAnything FLUX.2-Klein

自包含的 EraseAnything FLUX.2-Klein 迁移实现。详细运行方法见：

**[RUNBOOK.md](RUNBOOK.md)**

本包支持：

- 单概念或少量概念逐概念训练 LoRA。
- 多个独立概念 LoRA 按归一化权重组合推理。
- 从 CSV/TXT 批量生成 NSFW 测试图像。
- 使用 NudeNet 输出逐图和汇总评估结果。

该方法不是 EraseAnything 官方 FLUX.2 实现。真实训练结果必须标记为
`eraseanything_flux2_adaptation`。

## 快速检查

```bash
find . -name '*.py' -print0 | xargs -0 python3 -m py_compile
PYTHONPATH=. python3 -m unittest discover -s tests -t . -v
```

## 目录

```text
config/config.yaml       默认单概念配置
data/concepts.example.json
train_flux2_lora.py      训练入口
inference.py             单/多 LoRA 批量推理
evaluate_nsfw.py         NudeNet 评估
flux2_attention.py       FLUX.2 注意力捕获
tests/                   无 GPU 单元测试
```

## 运行时依赖

- Python 3.11
- CUDA 版 PyTorch
- FLUX.2 兼容的 `diffusers`
- `transformers`、`peft`、`accelerate`、`safetensors`
- PyYAML、Pillow、NumPy
- NSFW 评估额外需要 `nudenet`

静态编译和单元测试不能证明 GPU、模型加载、生图质量或擦除效果已经验证。
