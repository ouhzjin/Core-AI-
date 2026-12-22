# Core-AI｜动态与穿戴心电核心算法平台研发计划

- **文档版本：** v0.1.0（初始研发计划）
- **编制日期：** 2026-12-16
- **项目：** https://github.com/ouhzjin/Core-AI-
- **状态：** 规划阶段；尚未训练、评测或完成临床验证
- **第一阶段预期用途：** 科研与算法研发原型，向 ECG Studio 2.0 输出结构化分析结果，尚不用于自主临床诊断或实时医疗告警。

## 1. 项目目标

建设独立、自主可训练、可扩展、可验证、可追溯的动态心电分析引擎，支持传统 Holter、连续单导/少导联穿戴心电、智能心电衣。以真实原始 ECG 波形为核心，建立质量判定、心拍定位、心拍分类、形态模板、事件定版、联律确认、统计分析、标准化输出的全流程。

总体技术路线：共享多尺度 ECG 编码器 + 专业任务头 + 患者级心拍形态聚类 + 心律时序模型 + 可版本化规则引擎 + 确定性统计引擎 + 临床复核。

首个里程碑：使用公开研究数据，实现单导联 ECG 从原始波形输入到质量、心拍、PAC/PVC 候选、AF 候选、联律、统计及结构化 JSON 输出的完整闭环。先横向打通流程，再逐模块提高精度并增加临床可验证类别。

## 2. 总体架构

```mermaid
flowchart TD
    A[Holter / Wearable ECG / ECG Clothing] --> B[统一数据接入与时间轴]
    B --> C[设备与导联适配]
    C --> D[共享多尺度 ECG Encoder]
    D --> E[采样点级分支: 质判 / QRS / 波形界定]
    D --> F[心拍级分支: 分类 / Embedding]
    D --> G[时序分支: 心律与事件边界]
    E --> F
    F --> H[患者级形态模版]
    F --> G
    E --> I[质量与不确定性校验]
    H --> I
    G --> I
    I --> J[事件定版与联律规则引擎]
    J --> K[统计与测量引擎]
    K --> L[JSON / Parquet / WFDB / API]
    L --> M[ECG Studio 2.0 与人工复核]
    M --> N[审核样本池]
    N --> O[版本化训练与独立验证]
    O --> D
```

- 原始波形永远保留，不以滤波、重采样或模型输出覆盖原数据；同时保存校准增益、单位、设备、导联、原始采样率、时间起点及缺失区间。
- 训练可采用统一的工作采样率（V1 计划为 250 Hz）；保留工作坐标与原始采样坐标的可逆时间映射，并对需要高采样率、幅值及低频保真度的测量建立专项分支。
- 离线 Holter 使用双向上下文；实时穿戴分析采用因果窗口与状态维护。分别验证精度、延迟与覆盖率。
- 多导联按导联质量、导联掩码、同步状态融合，不能假设所有设备或所有导联均有相同诊断能力。
- 对严重噪声、信号缺失、超出适用范围及不确定结果保留证据、拒判原因和人工复核标记；不能将不可分析片段等同于正常心律。

## 3. 模块与多头机制

| ID | 模块 | 主要方法 | 输出 | 优先级 |
|---|---|---|---|---|
| H1 | 信号质量判定 | 传统 SQI + 轻量 CNN/TCN；可选运动/阻抗融合 | 质量区间、噪声类型、分任务可用性 | P0 |
| H2 | QRS/心拍定位 | XQRS 等基线 + 1D U-Net/高分辨率 CNN | 每个心拍的全局采样点、定位置信度、RR | P0 |
| H3 | P/QRS/T 波形界定 | 1D U-Net、多尺度解码、可见性掩码 | 起止点、峰值、PR/QRS/QT、测量可信度 | P1 |
| H4 | 心拍分类 | 形态 ResNet + RR MLP + 相邻心拍上下文 | 基础心拍类型、可选形态属性、各类概率 | P0 |
| H5 | 形态表征与心拍模板 | 波形相关性、对比学习、128 维 embedding、HDBSCAN/K-Means | 模板簇、代表心拍、簇纯度、离群点 | P1 |
| H6 | 心律识别 | 连续 ECG + 心拍/RR 序列 TCN 或 Transformer | 心律候选、基础心律与频率状态 | P0 |
| H7 | 事件起止边界 | 时序分割、边界回归、事件候选归并 | 起止采样点、时长、关联心拍、证据 | P1 |
| H8 | 联律候选及确认 | V1 有限状态机与临床规则；后续可加入学习头 | 二联律、三联律、成对及连续异位心拍 | P1 |
| H9 | 不确定性与错误风险 | 置信度校准、质量信息、模型分歧与 OOD 监测 | 拒判/待复核标记、风险与置信度 | P0 |

### 3.1 质量判定

支持基线漂移、运动伪差、肌电、工频、接触异常、平线、削顶、数据缺失等质量标签；噪声类型多标签，质量等级单独描述。

按任务输出 qrs_usable、rhythm_usable、morphology_usable 和有效区间，而非对记录仅做简单好坏二分类。疑似高风险心律或质量冲突必须保留原始证据，不静默丢弃。

### 3.2 心拍定位、界定与分类

QRS 定位以采样点概率图和基准点偏移为核心，支持倒置、宽 QRS、低振幅、起搏相关波形；对漏检、重检、T 波误检及窗口边界设置专项测试。波形界定用于 P/QRS/T 起止点与 PR、QRS、QT 等测量，无法界定时输出缺失值与原因。

内部标签建议分层：N（非异位相关基类）、S（室上性异位）、V（室性异位）、F（融合）、P（起搏）、U（未判定），结合束支阻滞、差异传导、提前性、逸搏等属性。实际临床语义与 AAMI 评测映射另行制定；不同来源的 Q、P 等符号不能直接混用。

心拍分类要融合局部波形、前后 RR 与相邻心拍；不把基础心律分类标签直接替代心拍类别。

### 3.3 自动模板与事件定版

先以患者内波形相关性做模板基线，再训练心拍 embedding，依据形态、RR、上下文与分类置信度聚类。模板支持代表性真实心拍、中位模板、簇内一致性及离群样本；不对低纯度形态簇强制批量改类。

事件记录按“候选检测 → 边界定位 → 证据与规则核验 → 事件状态 → 人工复核”处理。事件类型、规则阈值、最短持续时间、边界误差容许度均版本化，由具体预期用途与临床规范确认。

心律和事件可共存：房颤期间仍可能出现室性异位心拍。需要独立的原始 ECG 时序分支，以涵盖无法依赖常规 QRS 检测的异常波形。严重室速、室颤、传导阻滞、起搏等扩展类别必须有专项训练数据、明确适用范围及独立验证后才可使用。

### 3.4 联律及统计引擎

以稳定的全程心拍 ID 建立有限状态机：房性/室性二联律、三联律、成对、连发、长间歇等候选。按质量、连续性、频率、模式和临床配置确认。事件关联既有心拍，不复制计数实体。

统计支持记录/有效/缺失时长、总心拍及未分类数、PAC/PVC 数量与负荷、AF/AFL 事件次数与时长、最高/最低/平均心率、一小时趋势、NN 间期 HRV、散点图与直方图；适用性确认后逐步扩展 PR/QRS/QT/QTc、ST 等测量。

所有统计定义固定分母、时间单位、质量掩码与版本。例如 PVC 负荷可按有效可分类心拍为分母，AF 负荷可按可分析心律时长为分母，同时披露总记录时长、不可分析时长与按总时长计算的已识别比例；最终报告口径以明确的临床统计规范为准。统计结果与人工修订同步重算，不对缺失时段推断正常。

## 4. 训练模型设计

### 4.1 V1 建议配置（待实验验证）

| 项目 | 初始实验配置 |
|---|---|
| 框架 | PyTorch |
| Encoder | 1D ResNet 通道 32/64/128/256 |
| Sample decoder | U-Net 或高分辨率 CNN |
| Beat branch | 心拍形态 + RR Feature MLP + TCN |
| Rhythm branch | 多尺度 TCN；后续比较 Transformer |
| 输入 | B × C × T，含导联与任务掩码 |
| 采样率 | 工作采样率 250 Hz；保留原始数据及高采样率分支 |
| 局部窗口 | 16 s（4000 个采样点）；8 s 步长 |
| 心律上下文 | 10/30/60 s 多尺度实验 |
| 参数规模 | 初步目标 2–8M，依据实际实现测量 |
| Embedding | 128 维 |
| 优化器 | AdamW，初始 LR 3e-4 |
| Batch size | 16–64，按显存和任务动态调整 |
| 加速 | AMP；按设备验证兼容性 |
| 策略 | 先各头基线与预训练，再共享编码器联合微调 |

损失函数按任务和有效标签掩码加权：质量交叉熵/多标签 BCE；QRS 与波形分割 Focal/Dice/边界损失；心拍分类加权 CE；embedding 监督对比损失；心律分类及事件边界损失。缺失标签不参与相应任务损失，不视为阴性。联合后必须做各头性能回归，并在出现负迁移时支持独立分支；需要时研究 GradNorm/PCGrad。

### 4.2 演进路线

- V1：轻量 CNN + U-Net + TCN，多任务闭环。
- V2：Beat/Waveform Transformer、患者级模板、跨设备适配与时序增强。
- V3：利用大规模未标注 ECG 自监督掩码学习、对比学习和跨域微调；比较 ECG-FM 等开放基础模型。先评估其在长程单导数据上的迁移效果，而非假设静息十二导联预训练模型可直接用于 Holter。
- ECG-R1 类协议引导推理研究仅作为上层证据组织、报告解释参考，不代替底层采样点测量、统计与临床责任。

## 5. 数据与标注策略

| 数据集 | 主要用途 | 优先级 |
|---|---|---|
| [MIT-BIH Arrhythmia](https://physionet.org/content/mitdb/) | QRS、心拍分类基线 | P0 |
| [MIT-BIH Noise Stress Test](https://physionet.org/content/nstdb/) | 噪声、鲁棒性 | P0 |
| [Icentia11k](https://physionet.org/content/icentia11k-continuous-ecg/1.0/) | 连续单导心拍、AF/AFL、自监督训练 | P0 |
| [Long-Term AF Database](https://physionet.org/content/ltafdb/) | 长程 AF 事件 | P0 |
| [CPSC 2021](https://physionet.org/content/cpsc2021/) | AF 边界 | P0 |
| CPSC 2020 | 长程室上性/室性早搏 | P0 |
| [QT Database](https://physionet.org/content/qtdb/) | 波形起止及间期 | P1 |
| [LUDB](https://physionet.org/content/ludb/) | P/QRS/T 波形界定 | P1 |
| [BUT QDB](https://physionet.org/content/butqdb/) | 穿戴信号质量与运动 | P1 |
| [CACHET-CADB](https://pmc.ncbi.nlm.nih.gov/articles/PMC9283915/) | 自由活动场景、上下文 | P1 |
| [PhysioNet/CinC 2017](https://moody-challenge.physionet.org/2017/) | 单导短时心律/噪声 | P1 |
| [PTB-XL](https://physionet.org/content/ptb-xl/) | 多导预训练 | P2 |
| [CU Ventricular Tachyarrhythmia](https://physionet.org/content/cudb/) | 复杂室性心律专项研究 | P2 |

Icentia11k 为重要的连续单导 ECG 数据来源，约 11,000 名患者、27.74 亿标注心拍、250 Hz，完整解压约 1.1 TB。先选取约 100 名受试者做数据和训练调试，再扩充至 500–1000 名及更大分层子集；不盲目下载全量。其 Q 为未定义/不可分类心拍，不等同于噪声；心律标签范围有限，不能据此训练所有异常。

统一 dataset manifest 记录来源、版本、采样率、单位、导联、患者/记录 ID、任务标签可用性、授权/许可证、数据哈希、拆分和转换参数。按患者拆分训练/验证/测试，另行设置跨设备、跨中心、跨数据库外部测试。识别重复来源、相邻片段及衍生数据（如 MIT-BIH 对应的噪声增强、QTDB 摘录），防止泄漏。稀有类分层采样在拆分后进行。

数据增强包括基线漂移、肌电、工频、运动伪差、信号幅值/极性变化、合理重采样、缺失及导联掩码。变换必须保持标签语义，涉及节律变化或无法判定时重新处理标签。

自有设备数据：睡眠、静息、步行、跑步、上下楼、接触异常、不同体位、设备和导联；同步参考 Holter 配对采集、专家标注及争议仲裁。真实患者数据未经适用授权、去标识化、数据处理与跨境合规审查，不得上传个人 Colab/Drive 或提交 GitHub。公开数据、代码及权重的商业使用权也须逐项核验。

## 6. 标准化数据契约

| 实体 | 核心内容 |
|---|---|
| recordings | record_id、设备、导联、原始/工作采样率、原始时间轴、单位 |
| quality_intervals | 起止采样点、噪声、分任务可分析性 |
| beats | beat_id、原始 QRS 基准点、类别、RR、置信度 |
| wave_delineations | 波形起止、测量结果、缺失/无效原因 |
| templates | 模板 ID、关联心拍、代表波形、簇纯度 |
| rhythm_intervals | 基础心律、起止、质量、来源 |
| events | event_id、候选类型、边界、证据、状态、版本 |
| event_beats | event_id 与已有 beat_id 关联 |
| statistics | 统计口径、分母、单位、时间范围、值 |
| review_logs | 原始/修订值、审核状态、时间、版本及重算记录 |

统一采用全局原始采样点及明确的半开区间 [start, end)，缺失值使用 null 和原因字段，不用 0 伪装测量。模型推理和人审修订均保留来源、模型版本、规则版本、schema 版本。内部 JSON Schema + Parquet + WFDB；部署阶段根据实际需求实现 HL7 FHIR Observation/DiagnosticReport、DICOM Ambulatory ECG IOD 适配器及适用术语、单位编码。

## 7. Google Colab 训练与工程结构

代码与配置在 GitHub，Google Colab 为训练交互入口，研究数据与模型权重置于授权存储。训练核心必须模块化，不把算法逻辑全部写在 Notebook 中。Git 不提交原始数据、权重、个人身份信息、环境密钥及 token。

建议目录（未来创建，不代表已实现）：

```text
Core-AI-/
  README.md
  AGENTS.md
  pyproject.toml
  requirements.txt
  docs/
    PROJECT_PLAN.md
    ARCHITECTURE.md
    LABEL_STANDARD.md
    DATA_DICTIONARY.md
    DATASET_REGISTRY.md
    CLINICAL_RULES.md
    VALIDATION_PROTOCOL.md
    PROJECT_STATE.md
  configs/{datasets,model,training,rules,devices}.yaml
  notebooks/
    00_environment.ipynb
    01_prepare_data.ipynb
    02_quality_train.ipynb
    03_qrs_train.ipynb
    04_delineation_train.ipynb
    05_beat_train.ipynb
    06_rhythm_train.ipynb
    07_multitask_train.ipynb
    08_full_record_test.ipynb
    09_export_model.ipynb
  ecg_core/
    data/
    preprocess/
    backbones/
    heads/
    templates/
    events/
    rules/
    statistics/
    schemas/
    training/
    evaluation/
    inference/
  scripts/
  tests/
```

计算：优先 T4 等可用 GPU 小规模调试，较大多任务模型按可用性评估 L4/A100 等；不预先承诺 Colab 算力、时限或费用。24h/250 Hz 单导约 2160 万采样点；分块读取、重叠滑窗，融合预测边界，全局去重、RR 连续性检查和跨窗口事件归并。实时与离线分别测试。

checkpoint 保存权重、优化器、调度器、AMP、epoch/step、随机状态、拆分/数据版本及验证结果；记录代码 commit、配置、依赖、吞吐和硬件。断线后支持续训。Notebook 每个任务可单独运行，输出独立指标、可视质检和模型文件。后期导出 ONNX 等部署格式并做推理一致性测试。

推荐开源工具：[WFDB Python](https://github.com/MIT-LCP/wfdb-python)、[NeuroKit](https://github.com/neuropsychology/NeuroKit)、[torch_ecg](https://github.com/DeepPSP/torch_ecg)、[ECG-FM](https://github.com/bowang-lab/ecg-fm)、SciPy、scikit-learn、PyTorch、HDBSCAN、ONNX Runtime。每项先校验许可、版本和依赖；核心算法应可替换、可独立测试。

## 8. 评估与阶段验收

逐模块及端到端评估。心拍 Se/PPV/F1/定位误差、各类 PAC/PVC F1 及混淆矩阵、波形边界与间期误差、事件级 Se/PPV/每 24h 误报数、起止误差和 IoU、计数与疾病负荷误差、分质量/设备/患者子组性能、有效覆盖率及拒判风险、校准指标、推理耗时与资源占用。使用符合预定协议的独立测试结果和患者级统计置信区间。

初始内部挑战目标（未验证，非监管或临床合格线）：清晰波形 QRS Se/PPV ≥99%，PVC F1 ≥95%，PAC F1 争取 ≥90%，AF 事件 Se/PPV 争取 ≥95%。事件/统计规则、schema 及跨模块不变量的确定性测试用例须全部通过。不能以总体 Accuracy 替代稀有类、运动干扰、高风险异常及跨设备测评。

参考 ANSI/AAMI EC57、IEC 60601-2-47、IEC 62304、ISO 14971、IMDRF GMLP 和目标市场适用标准及产品技术要求；正式临床使用前由专业人员落实风险管理、独立外部验证、临床验证、审核流程、软件生命周期与适用注册要求。

## 9. 初步十二周研发路线（研究原型）

| 阶段 | 时间建议 | 交付物及验收门 |
|---|---|---|
| M0 项目立项 | 第1–2周 | 数据字典、标签规范、repo/Colab 环境、患者拆分、公开数据 smoke test |
| M1 基础波形 | 第3–4周 | SQI 与 QRS 基线、定位头训练、质量区间、全局采样点回映及测试 |
| M2 心拍分类 | 第5–6周 | PAC/PVC 分类与形态模板、波形界定实验、混淆矩阵、病例级误差复盘 |
| M3 心律事件 | 第7–8周 | AF/AFL 候选、事件边界、联律状态机、去重与确定性统计 |
| M4 多任务融合 | 第9–10周 | 联合训练、各头对照实验、校准、置信度及回归测试 |
| M5 全流程验证 | 第11–12周 | 连续记录端到端评估、标准输出、模型导出、API 原型、下一阶段缺口清单 |

周期依赖数据许可、计算资源和专业标注，临床验证、注册、生产部署及复杂异常专项数据建设不包含在初期十二周承诺内。

## 10. 产业、论文与专利参考

### 10.1 文献及参考项目

- [PhysioNet/CinC 2017：短时单导 AF 分类](https://moody-challenge.physionet.org/2017/)
- [Hannun et al., Nature Medicine 2019：动态单导 ECG 心律分类](https://doi.org/10.1038/s41591-018-0268-3)
- [自由活动场景长程 ECG 质判研究](https://pubmed.ncbi.nlm.nih.gov/31995473/)
- [2021 ECG U-Net 波形界定研究](https://doi.org/10.1038/s41598-020-79512-7)
- [2024 多类心律失常 ECG 分割研究](https://pmc.ncbi.nlm.nih.gov/articles/PMC11175442/)
- [ECG-FM 开放基础模型研究](https://pmc.ncbi.nlm.nih.gov/articles/PMC12530324/)
- [UI-Beat 不确定性多任务研究](https://pubmed.ncbi.nlm.nih.gov/40031551/)
- [ECG-R1 协议引导心电推理研究](https://arxiv.org/abs/2602.04279)

### 10.2 产业对标

- [iRhythm ZEUS FDA K213409](https://www.accessdata.fda.gov/cdrh_docs/pdf21/K213409.pdf)：心拍、连续心拍、心律及心率分析，专业人员复核；重点研究长程分析服务闭环。
- [Philips Cardiologs](https://www.usa.philips.com/healthcare/service/cardiology-solution-clinicians)：云端动态 ECG 分析和专业工作流。
- GE HealthCare：心拍相似性、模板聚类与人工审核，参考公开专利。
- [Cardiomatics](https://cardiomatics.com/)：云端动态 ECG 分析与设备兼容。
- [Boston Scientific BodyGuardian](https://www.cdx.bostonscientific.com/us/en/healthcare-professionals/cardiac-monitor/technical-specifications.html)：多种采样率和单/多导设备适配。
- [AliveCor Kardia](https://www.alivecor.com/) / [Apple Watch ECG](https://support.apple.com/en-us/120278)：短时少导联反馈、无法判定与差质记录处理。
- [乐普 AI-ECG](https://lepumedical.com/product_AI-ECG.html?type=ai-wrap)、[纳龙健康](https://www.nlhealth.com.cn/ai/353.html)、[善行医疗](https://www.benefm.com/)：国内心电 AI、动态心电与穿戴 ECG 场景参考。

企业公开描述并不等同于其完整内部模型、数据或独立性能结论。

### 10.3 代表性专利研究线索

| 公开号/授权号 | 方向 |
|---|---|
| [US20180242872A1](https://patents.google.com/patent/US20180242872A1/en) | 高频与低频信号质量判定 |
| [WO2020161605A1](https://patents.google.com/patent/WO2020161605A1) | 波形界定、心拍提取聚类 |
| [US20210204884A1](https://patents.google.com/patent/US20210204884A1/en) | 心拍相似性深度神经网络 |
| [US12016694B2](https://patents.google.com/patent/US12016694B2/en) | ECG 界定与分类 |
| [US11974852B2](https://patents.google.com/patent/US11974852B2/en) | 伪差分析及异常电极识别 |
| [US20240120112A1](https://patents.google.com/patent/US20240120112A1/en) | 心拍聚类 |
| [US20240315632A1](https://patents.google.com/patent/US20240315632A1/en) | 生理信号错误分类预测 |

此为非穷尽代表性技术调研，不构成自由实施或法律结论。商业开发应结合目标市场专利族、权利要求、法律状态和专业 FTO 检索，制定独立实现方案。

## 11. 项目执行原则及下一步

- 当前只确定计划；训练指标、模型权重和临床功能均尚未产出。
- 下一步 M0：建立项目规范文件、数据接口、配置、数据拆分工具、Google Colab 环境与首个公开数据 smoke test。
- 后续每次提交明确说明变更、当前测试结果、未解决问题及下次实施任务，更新 PROJECT_STATE.md；允许多开发账号或开发工具依据同一版本、规范和测试继续协作。
- 对生理信号、模型、规则与报告保存可追溯版本；所有医疗相关新增能力应先限定科研用途、建立专项验收与复核路径。
- 保持用户授权与隐私边界；不在公开仓库提交专有患者数据、密钥、账户信息、内部敏感资料或未获许可的第三方内容。

### M8B — Temporal H4/H8 on actual detected streams

After M8A alignment, use a frozen localization/classification chain, offline temporal context and head-specific supervision to compare event-only learning, joint residual beat/event learning and probability-only ablation. Apply development-only guards on beat classification and strict proxy event evidence, retaining reference-scoped scoring and signal-only review output separately. See [M8B protocol](M8B_SEQUENCE_PROTOCOL.md). This is an intermediate multi-head experiment, not final shared-encoder clinical validation; independent rhythm/interval/quality head work and locked independent-cohort evaluation remain necessary.
