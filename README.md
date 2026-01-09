# SFT-VLM-RSCD
一个基础的微调实验，主要用于大模型在遥感领域的变化检测应用能力测试。实验均以跑通流程为主，优化方面有待提升。

  -实验目的：微调Qwen3，实现遥感变化的类别分类。
  
  -使用框架：swift
  
  -使用数据集：SECOND
  
  -微调模型：Qwen3-VL-8B-Instruct
  
  -实现：输入变化的图像对，输出变化的种类（变化种类与SECOND中的土地利用类别保持一致）

# 环境配置
本实验需要配置数据处理环境、Swift框架环境。

数据处理环境需要安装cv2、numpy、shapely等库，请根据所运行的处理脚本自行安装。

ms-swift 是一个由 ModelScope 社区开发的 Python 框架，专为大语言模型（LLM）和多模态大模型的微调、推理、评估、量化和部署而设计。ms-swift安装请参考：https://github.com/modelscope/ms-swift/blob/main/README_CN.md

请自行运行参考路径下的测试案例以确保环境已经成功安装。

# 数据准备
SECOND是一个语义变化检测数据集，它从多个平台和传感器收集了4662对航空图像。 这些图像对分布在杭州，成都和上海等城市。 每个图像的尺寸为512 x 512，并在像素级别进行注释。 第二个重点是6种主要的土地覆盖类别，即非植被地表，树木，低植被，水，建筑物和游乐场，它们经常涉及自然和人为的地理变化。
下载SECOND数据集：https://captain-whu.github.io/SCD/

下载数据集后，将每张影像对中的的变化区域和不变区域分别进行裁剪，得到单个的变化/不变区域图像（矩形区域）和变化类别。运行以下脚本实现变化样本与不变样本对的构建：
```
python pre-process/GT_to_patch.py
```
裁剪所有变化区域，得到变化区域样本
```
python pre-process/second_2_unchange_patch.py
```
裁剪不变化区，得到不变化区域样本，样本数量可以指定
```
python pre-process/change_2_unchange_patch.py
```
从变化样本对中随机抽取指定数量的t1时刻裁剪后图像，生成不变的恒等样本、光影扰动样本、几何微移样本及混合扰动样本

变化样本生成后的文件名为：“00003_region1_Vegetation_to_N.v.g.surface_t1.png”，分别代表“原图像编号_裁剪区域在图像中的编号_变化前类别_to_变化后类别_t1时刻/t2时刻”

不变样本生成后的文件名为：“uc00000_region28_N.v.g.surface_to_N.v.g.surface_t1.png”，分别代表“unchange缩写+原图像编号_裁剪区域在图像中的编号_类别_to_类别_t1时刻/t2时刻”

注意，由于部分不变样本由原始数据的不变背景中随机裁剪生成，故没有语义信息，均将类别定义为“Background”

生成变化与不变样本对后，将其分别放入两个文件夹，并运行以下代码生成用于微调的jsonl数据：
```
python pre-process/generate_change_or_not_reason_json.py
```

最终生成的jsonl文件中数据示例：
{"messages": 

[{"role": "user", "content": "<image1><image2>请分析两张影像是否发生土地利用变化，并给出判断结果、变化类型及理由。"}, 

{"role": "assistant", "content": "发生变化。\n变化类型：Tree → N.v.g.surface。\n理由：该区域由 Tree 转变为 N.v.g.surface，地物的语义属性发生了本质改变，属于明显的土地利用变化。"}],

"images": ["../01085_region16_Tree_to_N.v.g.surface_t1.png", "../01085_region16_Tree_to_N.v.g.surface_t2.png"]}

# 微调指令
运行以下指令以对Qwen3进行微调：
```
swift sft \
    --model Qwen/Qwen3-VL-8B-Instruct \
    --train_type lora \
    --dataset /datasets/second_train_v1.jsonl \
    --torch_dtype bfloat16 \
    --num_train_epochs 5 \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --learning_rate 2e-5 \
    --lora_rank 8 \
    --lora_alpha 32 \
    --target_modules all-linear \
    --gradient_accumulation_steps 16 \
    --eval_steps 20 \
    --save_steps 20 \
    --save_total_limit 2 \
    --logging_steps 5 \
    --max_length 4096 \
    --output_dir /youroutputdir \
    --system 'You are a professional assistant of remote sensing change detection.' \
    --warmup_ratio 0.05 \
    --dataloader_num_workers 0 \
    --dataset_num_proc 1 \
    --model_name 'qwen-cd' \
    --model_author 'You' \
    --gradient_checkpointing true
```
以上指令适用于24GB 4090×2

# 测试
微调训练后，运行以下代码用于单个样本测试：
```
python qwen3vl_cd_test.py
```
运行结果示例：

<img width="700" height="85" alt="image" src="https://github.com/user-attachments/assets/6df0ce46-f4f0-4054-b2b7-ea14d3c3bc8a" />
