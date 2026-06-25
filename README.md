# LFM 雷达六类干扰仿真

本项目基于复基带 LFM 脉冲雷达体制，完成单点目标回波、接收机噪声、六类典型干扰信号的仿真，并输出距离压缩、距离-多普勒二维图、三维图、局部放大图和数值指标。

当前包含的场景为：

- `baseline`：无干扰基线。
- `am_noise`：噪声调幅压制干扰。
- `fm_noise`：噪声调频压制干扰。
- `comb_spectrum`：梳状谱欺骗干扰。
- `frequency_shift`：移频转发欺骗干扰。
- `isrj`：间歇采样转发干扰。
- `cosine_phase`：余弦调相欺骗干扰。

## 1. 使用 Anaconda 创建环境

建议使用独立 Conda 环境运行，避免和系统 Python 或其他项目依赖冲突。下面以 Python 3.12 为例：

```bash
conda create -n radar-jamming python=3.12 -y
conda activate radar-jamming
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

依赖文件 `requirements.txt` 当前包含：

```text
numpy>=2.0,<3
scipy>=1.13,<2
matplotlib>=3.9,<4
PyYAML>=6,<7
pytest>=8,<10
```

安装后可检查解释器和主要依赖是否可用：

```bash
python --version
python -c "import numpy, scipy, matplotlib, yaml; print('environment ok')"
```

如果使用 PyCharm，可在项目解释器中选择类似下面的 Conda 环境解释器：

```text
D:\anaconda3\envs\radar-jamming\python.exe
```

实际路径以本机 Anaconda 安装目录为准。

## 2. 环境与仿真配置

项目的主要配置文件为 `configs/default.yaml`。运行时默认读取该文件，也可以通过 `--config` 指定其他 YAML 配置。

配置文件的顶层结构如下：

```yaml
seed: 20260621
output_dir: outputs

radar:
  carrier_hz: 1.0e10
  bandwidth_hz: 1.0e7
  pulse_width_s: 1.0e-5
  sampling_rate_hz: 2.0e7
  prf_hz: 5.0e3
  pulses: 64
  range_window: blackmanharris
  doppler_window: blackmanharris

target:
  range_m: 8000.0
  velocity_m_s: 15.0
  amplitude: 1.0

noise:
  snr_db: 20.0

plot:
  range_min_m: 0.0
  range_max_m: 15000.0
  db_min: -60.0
  db_max: 20.0
  show: false
  dpi: 200

jammers:
  am_noise: {}
  fm_noise: {}
  comb_spectrum: {}
  frequency_shift: {}
  isrj: {}
  cosine_phase: {}
```

常用配置含义：

- `seed`：随机数种子。保持不变时，噪声和仿真结果可复现。
- `output_dir`：图片、指标 JSON 和汇总 CSV 的输出目录。
- `radar.carrier_hz`：雷达载频，用于计算波长和速度轴。
- `radar.bandwidth_hz`：LFM 带宽，距离分辨率约为 `c / (2B)`。
- `radar.pulse_width_s`：脉冲宽度，调频斜率 `K = B / Tp`。
- `radar.sampling_rate_hz`：复基带采样率，需要不小于 LFM 带宽。
- `radar.prf_hz`：脉冲重复频率，决定最大不模糊距离和速度范围。
- `radar.pulses`：相干处理脉冲数，影响多普勒分辨率。
- `target.range_m`、`target.velocity_m_s`：点目标距离和径向速度。
- `noise.snr_db`：接收机加性复高斯白噪声的输入信噪比。
- `plot.show`：是否在运行结束后弹出 Matplotlib 图窗。
- `plot.dpi`：保存图片分辨率。
- `jammers.<scenario>.jsr_db`：对应干扰场景的输入干信比。

默认参数下：

- 距离分辨率约为 `15 m`。
- 最大不模糊距离约为 `30 km`。
- 最大不模糊速度约为 `±37.5 m/s`。
- 目标位于 `8 km`，径向速度为 `15 m/s`。

## 3. 项目运行

在项目根目录下运行全部场景：

```bash
conda activate radar-jamming
python main.py
```

等价于：

```bash
python main.py --scenario all --config configs/default.yaml
```

只运行某一个场景：

```bash
python main.py --scenario isrj
python main.py --scenario frequency_shift
```

指定自定义配置文件：

```bash
python main.py --config configs/default.yaml --scenario all
```

运行后弹出 Matplotlib 图窗：

```bash
python main.py --scenario all --show
```

强制不弹窗，只保存图片：

```bash
python main.py --scenario all --no-show
```

每个场景的输出目录为：

```text
outputs/<场景名>/
```

每个场景会生成：

- `diagnostics.png`：四联诊断图。
- `range_doppler_2d.png`：二维距离-多普勒图。
- `range_doppler_3d.png`：三维距离-多普勒曲面图。
- `range_doppler_zoom.png`：梳状谱、ISRJ、余弦调相场景的局部 RD 放大图。
- `metrics.json`：该场景的数值指标。

全部场景的指标汇总保存在：

```text
outputs/summary.csv
```

可运行测试确认环境与核心仿真流程正常：

```bash
python -m pytest
```

## 4. 基本雷达信号模型

发射 LFM 脉冲采用复基带形式：

```text
s(t) = rect(t / Tp) * exp(j * pi * K * (t - Tp/2)^2)
K = B / Tp
```

其中：

- `Tp` 为脉冲宽度。
- `B` 为 LFM 带宽。
- `K` 为调频斜率。
- `rect(t / Tp)` 表示脉冲时宽内为 1，脉冲外为 0。

点目标采用窄带停跳模型，目标回波为：

```text
x_target(p, t) = A * s(t - tau) * exp(j * 2*pi*fd * (t + p/PRF))
tau = 2R / c
fd = 2v / lambda
```

其中：

- `R` 为目标距离。
- `v` 为目标径向速度。
- `c` 为光速。
- `lambda = c / fc` 为雷达波长。
- `p` 为脉冲序号。

接收信号由目标、干扰和接收机噪声叠加：

```text
x_receive(p, t) = x_target(p, t) + x_jammer(p, t) + w(p, t)
```

处理流程为：

1. 对每个脉冲进行匹配滤波，得到距离压缩结果。
2. 沿慢时间加窗。
3. 对慢时间做 FFT，得到距离-多普勒结果。
4. 根据距离轴、速度轴和理想目标峰值计算指标。

## 5. 各类干扰信号模型

下面的 `A_jsr` 表示按配置中 `jsr_db` 归一化后的干扰幅度，归一化参考为目标回波有效功率。

### 5.1 噪声调幅干扰 `am_noise`

噪声调幅干扰使用带限高斯噪声调制载波幅度。代码中默认采用抑制载波模型：

```text
j_AM(p, t) = A_jsr * [L + m*n_B(p, t)] * exp(j*2*pi*f0*(t + p/PRF))
```

其中：

- `n_B(p, t)` 为带限高斯噪声。
- `m` 为 `modulation_index`。
- `L` 为 `carrier_leakage`，默认 `0.0`，表示抑制残余载波。
- `f0` 为 `carrier_offset_hz`。

主要配置：

- `jsr_db`：默认 `30 dB`。
- `noise_bandwidth_hz`：调制噪声带宽，默认 `8 MHz`。
- `modulation_index`：调幅深度，默认 `1.0`。
- `carrier_leakage`：残余载波比例，默认 `0.0`。

效果特点：能量在距离和多普勒维扩展，表现为压制性噪声背景；默认参数用于淹没相干处理后的点目标。

### 5.2 噪声调频干扰 `fm_noise`

噪声调频干扰先生成带限噪声，再对噪声积分形成随机相位，保持恒包络：

```text
j_FM(p, t) = A_jsr * exp(j * phi(p, t))
phi(p, t) = 2*pi*f0*(t + p/PRF) + 2*pi*Delta_f * integral(n_B(t) dt)
```

其中：

- `n_B(t)` 为带限低频噪声。
- `Delta_f` 为 RMS 频偏尺度，对应 `deviation_hz`。
- `f0` 为 `carrier_offset_hz`。

主要配置：

- `jsr_db`：默认 `20 dB`。
- `noise_bandwidth_hz`：调频噪声带宽，默认 `200 kHz`。
- `deviation_hz`：调频频偏尺度，默认 `4 MHz`。

效果特点：干扰幅度基本恒定，频谱由随机相位扩展形成压制效果。

### 5.3 梳状谱干扰 `comb_spectrum`

梳状谱干扰对截获的 LFM 脉冲生成多个等间隔频移的相干转发副本：

```text
j_comb(p, t) = A_jsr / sqrt(N) * sum[k=0..N-1] {
  s(t - tau0 - tau_r) * exp(j*(2*pi*f_k*(t - tau0 - tau_r) + phi_k))
} * exp(j*2*pi*(fd + fd_shift)*p/PRF)

f_k = (k - (N-1)/2) * Delta_f + f_center
```

其中：

- `N` 为 `tone_count`。
- `Delta_f` 为 `tone_spacing_hz`。
- `f_center` 为 `centre_offset_hz`。
- `tau_r` 为 `repeater_delay_s`。
- `phi_k` 由 `phase_mode` 决定，可为相干同相或固定随机相位。

快时间频移经过 LFM 匹配滤波后会映射为距离偏移：

```text
Delta_R ≈ c * Delta_f / (2K)
```

主要配置：

- `jsr_db`：默认 `15 dB`。
- `tone_count`：默认 `17` 个频移副本。
- `tone_spacing_hz`：默认 `500 kHz`。
- `repeater_delay_s`：默认 `10 us`。
- `phase_mode`：默认 `coherent`，可选 `random`。

效果特点：距离向出现等间隔假目标，所有假目标共用慢时间多普勒，通常排列在同一速度线上。

### 5.4 移频转发干扰 `frequency_shift`

移频转发干扰生成一个延迟的 LFM 相干副本，并叠加快时间频移和慢时间频移：

```text
j_FS(p, t) = A_jsr * s(t - tau0 - tau_r)
           * exp(j*2*pi*Delta_f_fast*(t - tau0 - tau_r))
           * exp(j*2*pi*(fd + Delta_fd_slow)*p/PRF)
```

其中：

- `tau_r` 为 `repeater_delay_s`。
- `Delta_f_fast` 为 `fast_frequency_shift_hz`。
- `Delta_fd_slow` 为 `slow_doppler_shift_hz`。

距离和速度偏移近似为：

```text
Delta_R ≈ c * Delta_f_fast / (2K)
Delta_v ≈ lambda * Delta_fd_slow / 2
```

主要配置：

- `jsr_db`：默认 `10 dB`。
- `repeater_delay_s`：默认 `10 us`。
- `fast_frequency_shift_hz`：默认 `1 MHz`。
- `slow_doppler_shift_hz`：默认 `600 Hz`。

效果特点：产生一个被移动到新距离、新速度位置的强假目标。

### 5.5 间歇采样转发干扰 `isrj`

ISRJ 采用周期门控截取 LFM 片段，并可对截取片段进行多次相干转发：

```text
g(t) = 1,  mod(t, Ts) < Tw
g(t) = 0,  otherwise

j_ISRj(p, t) = A_jsr / sqrt(M) * sum[m=0..M-1] {
  s(t - tau0 - tau_r - m*Delta_tau)
  * g(t - tau0 - tau_r - m*Delta_tau)
} * exp(j*2*pi*(fd + fd_shift)*p/PRF)
```

其中：

- `Ts` 为 `sampling_period_s`。
- `Tw` 为 `slice_width_s`。
- `M` 为 `repeat_count`。
- `Delta_tau` 为 `repeat_interval_s`。

主要配置：

- `jsr_db`：默认 `15 dB`。
- `repeater_delay_s`：默认 `10 us`。
- `sampling_period_s`：默认 `1 us`。
- `slice_width_s`：默认 `0.2 us`。
- `repeat_count`：默认 `1`。
- `repeat_interval_s`：默认 `0.0`。

效果特点：距离向形成由间歇采样结构导致的多假目标。默认配置保留明显采样间隙；当 `repeat_count > 1` 时，需要设置正的 `repeat_interval_s`。

### 5.6 余弦调相干扰 `cosine_phase`

余弦调相干扰对相干转发副本施加余弦相位调制：

```text
j_CP(p, t) = A_jsr * s(t - tau0 - tau_r)
           * exp(j * beta * cos(2*pi*fm*(t - tau0 - tau_r) + phi0))
           * exp(j*2*pi*fd*p/PRF)
```

由贝塞尔展开可知：

```text
exp(j*beta*cos(2*pi*fm*t)) = sum[n=-inf..inf] j^n * J_n(beta) * exp(j*2*pi*n*fm*t)
```

因此会产生多个按 `fm` 等间隔分布的边带假目标：

```text
Delta_R ≈ c * fm / (2K)
```

主要配置：

- `jsr_db`：默认 `10 dB`。
- `repeater_delay_s`：默认 `0 us`。
- `modulation_index_rad`：默认 `2.4 rad`。
- `modulation_frequency_hz`：默认 `1 MHz`。
- `initial_phase_rad`：默认 `0 rad`。

效果特点：在真实目标左右产生对称、等间隔的贝塞尔边带假目标。默认 `beta = 2.4` 接近零阶贝塞尔函数第一个零点，因此中心干扰阶被抑制，主要显示左右各 3 个离散峰。

## 6. 输出指标说明

每个 `metrics.json` 和 `outputs/summary.csv` 中包含：

- `configured_snr_db`、`measured_snr_db`：配置和实测信噪比。
- `configured_jsr_db`、`measured_jsr_db`：配置和实测干信比，`baseline` 为空。
- `global_peak_range_m`：距离-多普勒图全局峰值距离。
- `global_peak_velocity_m_s`：距离-多普勒图全局峰值速度。
- `target_cell_db`：真实目标单元相对理想目标峰值的 dB 值。
- `strongest_false_peak_db`：排除真实目标邻域后的最强峰值。
- `peak_sidelobe_ratio_db`：最强非目标峰与目标单元的相对强度。
- `rd_floor_db`：距离-多普勒幅度中位数噪声底。
