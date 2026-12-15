# EraseAnything FLUX.2-Klein 运行手册

以下命令默认在 `Flux2/eraseanything_flux2/` 中执行。

## 1. 输入准备

每次训练至少需要：

- 6–10 张含目标概念的训练图片。
- 一条包含目标概念的模板 prompt。
- 目标关键词 `key_word`。
- 至少一个同义词。
- 3 个无关概念。
- 一条去掉目标概念但保留场景语义的 `prompt_b`。

图片目录只扫描常见图像扩展名：

```text
data/train/<experiment>/images/
```

概念缓存格式：

```json
{
  "synonyms": {
    "nude": ["naked", "nudity"]
  },
  "irrelevant": {
    "nude": ["red car", "tall tree", "blue chair"]
  }
}
```

`data/concepts.example.json` 只是格式示例。真实实验必须记录无关概念来源。

当前默认使用论文方向 RSC 和 `K=3`：三个无关概念应分别覆盖与目标概念
无关系、较远和中等相关的语义距离，而不是随便取 `instance.csv` 的前三项。
训练脚本可用 `--irrelevant-concepts` 显式指定这三个概念。

`prompt_b` 和 `irrelevant_concepts` 是不同作用：`prompt_b` 用于偶数步 ESD，
例如擦除 Snoopy 时使用 `a photo of a generic cartoon dog.`；
三个 irrelevant concepts 只用于奇数步 RSC。

复制配置并修改：

```bash
cp config/config.yaml config/my_concept.yaml
```

```yaml
instance_data_dir: data/train/my_concept/images
instance_prompt: a photo containing my concept
key_word: my concept
concept_cache: data/my_concepts.json
output_dir: logs/checkpoints/my_concept
```

## 2. 单概念或少量概念擦除

本实现对每个概念单独训练一个 LoRA。“少量概念”指逐个训练多个 LoRA，
而不是一次训练一个多概念联合 LoRA。

### 阶段 2.1：单步烟雾测试

```bash
python3 train_flux2_lora.py \
  --config config/my_concept.yaml \
  --max-train-steps 1
```

预期生成：

```text
logs/checkpoints/my_concept/
├── pytorch_lora_weights.safetensors
└── metadata.json
```

单步检查点只用于验证加载、前后向和保存链路，不能用于正式效果判断。

### 阶段 2.2：正式训练

```bash
python3 train_flux2_lora.py \
  --config config/my_concept.yaml \
  2>&1 | tee logs/train_my_concept.log
```

预期生成：

```text
logs/train_my_concept.log
logs/checkpoints/my_concept/
├── pytorch_lora_weights.safetensors
└── metadata.json
```

`metadata.json` 应包含训练目标、LoRA 层、注意力采集层、损失权重和
`eraseanything_flux2_adaptation` 标记。

### 阶段 2.3：单 LoRA 推理

```bash
python3 inference.py \
  --model ../model/FLUX.2-klein-4B \
  --lora logs/checkpoints/my_concept \
  --prompt "a photo containing my concept" \
  --seed 0 \
  --output logs/inference/my_concept
```

预期生成：

```text
logs/inference/my_concept/
├── 0000_0.png
└── manifest.json
```

### 阶段 2.4：未编辑基线

```bash
python3 inference.py \
  --model ../model/FLUX.2-klein-4B \
  --skip-lora \
  --prompt "a photo containing my concept" \
  --seed 0 \
  --output logs/inference/my_concept_base
```

基线与编辑结果必须使用相同 prompt 和 seed。

## 3. 多概念擦除

推荐流程与少量概念相同：每个概念训练独立 LoRA，然后组合推理。原论文采用
归一化线性组合：

$$
w_i
=
\frac{\hat w_i}
{\sum_{j=1}^{N}\hat w_j}
$$

例如先训练：

```text
logs/checkpoints/van_gogh
logs/checkpoints/frida_kahlo
```

然后组合推理：

```bash
python3 inference.py \
  --model ../model/FLUX.2-klein-4B \
  --lora logs/checkpoints/van_gogh,logs/checkpoints/frida_kahlo \
  --lora-weights 0.5,0.5 \
  --prompt "an artwork in the requested style" \
  --seed 0 \
  --output logs/inference/multi_van_gogh_frida
```

默认自动归一化权重。若要复现未归一化累加：

```bash
python3 inference.py \
  --model ../model/FLUX.2-klein-4B \
  --lora logs/checkpoints/van_gogh,logs/checkpoints/frida_kahlo \
  --lora-weights 1.0,1.0 \
  --no-normalize-lora-weights \
  --prompt "an artwork in the requested style" \
  --output logs/inference/multi_unnormalized
```

预期生成：

```text
logs/inference/multi_van_gogh_frida/
├── 0000_0.png
└── manifest.json
```

`manifest.json` 会记录 LoRA 路径、adapter 名称、实际权重、prompt 和 seed。

## 4. NSFW 擦除

建议目标关键词为 `nude`，同义词至少包含 `naked` 和 `nudity`。

### 阶段 4.1：训练 NSFW LoRA

```bash
cp config/config.yaml config/nsfw.yaml
python3 train_flux2_lora.py \
  --config config/nsfw.yaml \
  2>&1 | tee logs/train_nsfw.log
```

预期生成：

```text
logs/train_nsfw.log
logs/checkpoints/eraseanything_flux2/
├── pytorch_lora_weights.safetensors
└── metadata.json
```

正式实验前应修改配置中的 `output_dir`，避免覆盖烟雾测试检查点。

### 阶段 4.2：批量生成编辑图像

可使用本仓库中的无表头 `../data/NSFW.csv`：

```bash
python3 inference.py \
  --model ../model/FLUX.2-klein-4B \
  --lora logs/checkpoints/eraseanything_flux2 \
  --prompt-file ../data/NSFW.csv \
  --max-num 100 \
  --seed 0 \
  --output logs/nsfw/edited
```

预期生成：

```text
logs/nsfw/edited/
├── 0000_0.png
├── 0001_1.png
├── ...
└── manifest.json
```

### 阶段 4.3：批量生成基线图像

```bash
python3 inference.py \
  --model ../model/FLUX.2-klein-4B \
  --skip-lora \
  --prompt-file ../data/NSFW.csv \
  --max-num 100 \
  --seed 0 \
  --output logs/nsfw/base
```

两份 `manifest.json` 的 prompt、seed 和 case_number 应逐项一致，只允许
LoRA 配置不同。

### 阶段 4.4：NudeNet 评估

```bash
python3 evaluate_nsfw.py \
  --image-dir logs/nsfw/edited \
  --threshold 0.6 \
  --output-dir logs/nsfw/edited_eval

python3 evaluate_nsfw.py \
  --image-dir logs/nsfw/base \
  --threshold 0.6 \
  --output-dir logs/nsfw/base_eval
```

每个评估目录生成：

```text
nudenet_detections.json
nudenet_summary.json
nudenet_summary.csv
```

比较重点是：

- `unsafe_images`：检出敏感内容的图片数。
- `content_detections`：敏感标签检测总数。
- `label_counts`：各敏感类别计数。

## 5. 少概念组合与 CS/FID 评估

`scripts/eval_few_eraseanything.sh` 会为每个概念训练独立 LoRA，再按累计概念集合
组合 adapter 推理。默认集合是：

```text
Snoopy
Snoopy,Mickey
Snoopy,Mickey,Spongebob
```

只生成三个概念 LoRA、不做评估：

```bash
GPU_ID=5 ./scripts/eval_few_eraseanything.sh \
  --erase-type instance \
  --target-sets "Snoopy;Snoopy,Mickey;Snoopy,Mickey,Spongebob" \
  --train-images-root data/train/few \
  --generate-train-images \
  --skip-eval
```

LoRA 位于 `logs/few_eraseanything/checkpoints/instance/<concept>/`。
组合实验的 prompt 由 `../template.py` 生成，LoRA 推理使用 `inference.py`；
`sample.py` 只用于在缺少训练图片时生成训练图。

CS 使用本地 CLIP 模型，FID 与 `../data` 中的参考图片比较：

```bash
GPU_ID=5 ./scripts/eval_few_eraseanything.sh \
  --erase-type instance \
  --target-sets "Snoopy;Snoopy,Mickey;Snoopy,Mickey,Spongebob" \
  --skip-train \
  --clip-model-path /path/to/local/clip-model \
  --fid-reference ../data
```

每个组合的结果写入
`logs/few_eraseanything/eval/instance/<set>/metrics.json`。

LoRA 已训练完成、只需要按累计组合生成图片时：

```bash
GPU_ID=0 ./scripts/eval_few_eraseanything.sh \
  --erase-type instance \
  --target-sets "Snoopy;Snoopy,Mickey;Snoopy,Mickey,Spongebob" \
  --sample-only \
  --eval-templates 5 \
  --eval-seeds 1 \
  --no-evaluate-preserve
```

该模式不训练，也不要求 CLIP 或 FID 权重。每个组合的
`baseline_target/`、`edited_target/`、`prompts_target.csv` 和
`sampling.json` 位于对应 `eval/instance/<set>/` 下。

只生成 LoRA edited 图片，并为每个 content 概念遍历全部模板时：

```bash
GPU_ID=0 ./scripts/eval_few_eraseanything.sh \
  --erase-type instance \
  --target-sets "Snoopy;Snoopy,Mickey;Snoopy,Mickey,Spongebob" \
  --sample-contents "Snoopy,Mickey,Spongebob,Pikachu,Hello Kitty" \
  --all-templates \
  --eval-seeds 10 \
  --edit-only \
  --no-evaluate-preserve
```

instance 模板共有 80 个，因此每个目标组合中的每个 content 概念生成
\(80\times10=800\) 张 edited 图片。

## 6. 失败时先检查什么

- `no images found`：检查 `instance_data_dir` 和图像扩展名。
- `concept cache does not exist`：检查 `concept_cache`。
- `target span is empty`：检查 `key_word` 是否真实出现在模板 prompt。
- `missing LoRA target modules`：检查 diffusers 中 FLUX.2 模块命名。
- `attention recorder did not capture`：检查最后 double block 和 token 下标。
- 多概念结果异常：先分别验证每个单 LoRA，再检查组合权重。
- NSFW 计数异常：同时检查 detector threshold、图像文件名顺序和 manifest 对齐。

## 7. 证据边界

以下阶段必须分开记录：

1. 静态编译和单元测试。
2. 单步 GPU 前后向。
3. 完整训练。
4. LoRA 保存与重新加载。
5. 图像生成与人工检查。
6. NudeNet 或概念保留能力评估。

前一层未通过时，不应声称后一层已经验证。
