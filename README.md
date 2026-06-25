[README.md](https://github.com/user-attachments/files/29325926/README.md)
# Radar-Jamming-Simulation# LFM雷达六类干扰仿真

本工程使用复基带脉冲体制，对单点目标进行脉冲压缩和慢时间多普勒处理，并分别展示三类压制性干扰和三类欺骗性干扰的距离-多普勒结果。

## 环境配置

推荐使用已创建的 Conda 环境：

```bash
conda activate radar-jamming
python -m pip install -r requirements.txt
```

在 PyCharm 中选择 `D:\anaconda3\envs\radar-jamming\python.exe` 作为项目解释器，然后直接运行 `main.py`。

## 运行

默认执行无干扰基线及全部六个干扰场景：

```bash
python main.py
```

指定场景、配置文件或关闭弹窗：

```bash
python main.py --scenario isrj --config configs/default.yaml --no-show
python main.py --scenario all --show
```

场景名称为 `baseline`、`am_noise`、`fm_noise`、`comb_spectrum`、`frequency_shift`、`isrj`、`cosine_phase`。

每个场景会生成：

- `diagnostics.png`：原有四联诊断图。
- `range_doppler_2d.png`：独立高清二维距离-多普勒图。
- `range_doppler_3d.png`：三维距离-多普勒曲面图。
- `range_doppler_zoom.png`：梳状谱、ISRJ 与余弦调相场景额外生成的局部 RD 放大图。
- `metrics.json`：该场景的数值指标。

总表为 `outputs/summary.csv`。全部距离-多普勒图使用无干扰理想目标峰值作为共同的 dB 参考。三维图的观察角度和最大距离向网格数可以在 `configs/default.yaml` 的 `plot` 配置中调整。

## 信号与干扰模型

发射信号为

```text
s(t) = rect(t/Tp) exp(j*pi*K*(t-Tp/2)^2),  K = B/Tp
```

点目标采用停跳模型，目标时延为 `2R/c`，多普勒频率为 `2v/lambda`。接收数据先按脉冲匹配滤波，再沿慢时间加窗并进行 FFT。

- 噪声调幅：默认采用抑制载波模型 `j(t)=A*n(t)*exp(j*2*pi*f*t)`，使带限高斯调制噪声同时覆盖距离和多普勒维；默认 JSR 为 30 dB，以淹没具有相干处理增益的点目标。`carrier_leakage` 可用于研究残余载波，设为 `1.0` 可恢复带载波调幅对照模型。
- 噪声调频：带限噪声积分后调制相位，保持恒包络。
- 梳状谱：对截获的 LFM 脉冲生成等间隔频移的相干转发副本。快时间频移经过脉冲压缩映射为等间隔距离假目标，所有副本共用慢时间多普勒，因此排列在同一速度线上；`phase_mode` 可选择 `coherent` 或 `random`。
- 移频：延迟相干 LFM 副本叠加快时间频移和脉间相位斜率。
- 间歇采样转发：采用重复式 ISRJ。周期门控截取 LFM 片段后进行多次相干转发，`repeat_count` 控制重复次数，`repeat_interval_s` 控制距离间隔；所有副本共用慢时间多普勒。默认采样周期2 μs、切片宽度0.4 μs、重复5次、转发间隔0.5 μs。
- 余弦调相：目标同距离的相干副本乘以余弦相位调制，在真实目标左右产生对称、等间隔贝塞尔边带假目标。默认调相指数2.4接近零阶贝塞尔函数首个零点，因此中心干扰阶被抑制，主要显示左右各3个离散峰。

全部参数均可在 `configs/default.yaml` 中修改。默认复基带参数的距离分辨率约为 15 m，最大不模糊距离约为 30 km，最大不模糊速度约为 ±37.5 m/s。

## 测试

```bash
python -m pytest
```

测试覆盖目标定位、干信比、FM恒包络、ISRJ占空比、移频假目标位置以及随机结果可复现性。
