# 长沙麻将 AI 与何切题库交接

**当前停在 M1.5 本地验收完成，下一步是 Colab 冒烟测试。** 已有 10 万局训练样本、笔记本和推理接口。尚未上传、训练或取得正式 ONNX 权重，线上陪打仍使用原策略。M1.4 选题工作按用户要求暂缓。

| 接手场景 | 从这里开始 |
| --- | --- |
| 在本机继续开发 | 保留当前工作区，先看 [架构与规则](ARCHITECTURE.md)，再按下文运行回归测试 |
| 交给 Colab 训练 | 取下方配套 ZIP 与笔记本，按[训练说明](training/colab/README.md)执行 |
| 换机器或交给其他开发者 | 使用下文的 Git 基线与增量源码包，训练文件单独移交 |
| 续做何切题库 | 先做 M1.4 的 20 道样题抽检，保留旧版题库供对照 |

## 下一步操作

1. 上传 [M15-Gen0-100000.zip](build/nanikiru/colab/M15-Gen0-100000.zip) 到 Google Drive 的「我的云端硬盘」根目录，保持原名。把 [M15-Gen0-100000.ipynb](build/nanikiru/colab/M15-Gen0-100000.ipynb) 导入 Colab，选择 GPU。使用这份已绑定摘要的笔记本，仓库里的 `training/colab/M15.ipynb` 是打包模板。
2. 保留 `RUN_TRAIN = False`，执行第 1、2 步。确认分片校验、训练与验证各三批、ONNX 单条与批量数值比对全部通过。出现异常时记录报错单元格、GPU 和 PyTorch 版本，保留检查点。
3. 通过后在第 3 步勾选 `RUN_TRAIN`，默认总计 3 轮、批量 512，显存不足先调到 256。断线后重跑准备步骤并再次执行第 3 步，可从最近完成的一轮恢复。云端保留 `last.pt` 与 `best.pt`。
4. 第 4 步生成 `MyDrive/changsha-maj/gen1-7cf367165715ce2f/Gen1-return.zip`。回传包应含 `Model_Weak.onnx`、`model.json`、`history.json`。该目录对应本次 ZIP，重新打包后以笔记本打印的位置为准。
5. 回接时检查 `smoke=false`、数据清单摘要、权重摘要、特征与动作版本。记录最佳轮次、`freeTop1`、`discardTop1`、`scoreMAE` 与吞吐。随后由宿主注入 ONNX Runtime，使用独立种子轮换座位，与 Gen 0 对战并核对净分和非法动作数。实测前保持房间默认策略不变。

本次 ZIP 共 324,540,624 字节，内含 80 个公开数据分片及清单、说明和训练脚本。笔记本会自动校验 ZIP。回传模型中的 `manifestSHA256` 应与下面第二行一致。

```text
ZIP SHA-256       7cf367165715ce2f9a4bddef92453293d015fadfd5f491e91bfa3b234a0481c2
清单 SHA-256      97a9e6f16e2fc2a072ac523839214267509ffaaa9f53d1673c181304bc47b5ac
```

## 已完成与待验收

| 阶段 | 已核实结果 | 接手注意事项 |
| --- | --- | --- |
| M1.1 | [RuleAdapter](src/mahjong-core/engine/RuleAdapter.ts) 覆盖起手、打牌、多人响应与海底，使用 [171 个固定动作编号](src/mahjong-core/engine/actionSpace.ts) | 陪打和何切共用规则，保留吃、碰、杠、听、和、过、开骰与四喜等动作。多人响应时用 `getDecisionSeat()` 取行动座位 |
| M1.2 | [查表与进张](src/mahjong-core/lookup/fastHand.ts) 已对照动态规划，单色表可用 `npm run table:m12` 重建 | 牌序为万、条、筒，每门 9 种，编号 0～26 |
| M1.3 | [百万局基准](M1.3百万局基准.md) 已跑完，8 线程，49,113,965 个决策，127.58 秒，384,968 steps/s | 仅有统计断点。这个速度没有计入训练分片导出、压缩或模型推理 |
| M1.4 | 暂缓。旧版 [questions.json](public/heqie/questions.json) 已有 1,000 道牌效题 | 新版仍需流式有界最小堆、同构去重、CPU Rollout 与样题抽检。旧题保留原路径，另存新版 |
| M1.5 | [导出器](scripts/nanikiru/export.ts)、[特征编码](src/mahjong-core/features/encoder.ts)、[训练脚本](training/colab/train.py) 和 [ONNX 接口](src/mahjong-core/inference/onnx.ts) 已就绪 | 本地只用模拟会话测过回接，真实模型、GPU 训练和实战能力待验证 |

### 首批训练数据与验收口径

- [本地分片目录](build/nanikiru/m15-100000-20261223/) 从种子 20261223 起，按整局划分，95,000 局训练共 4,662,515 条，5,000 局验证共 246,996 条。四局切换一次卡摸，固定抓四鸟，其他抓鸟档位仍需验证。
- 4,909,511 条记录覆盖所有 171 个动作编号。已核验合法标签、同一玩家的局末净分、实体牌守恒、公开与 Oracle 行对齐。独立复盘 200 局共 9,825 条，TypeScript 与 NumPy 的输入及掩码最大绝对误差为 0。
- 已从交付 ZIP 独立解压并遍历全部样本。验证集中有 176,003 条可用于比较切牌吻合率。准确率和实战收益仍待测量，不能用动作覆盖率代替。
- 策略只用本家可见输入 `features[B,64,27]` 和 `legal_action_mask[B,171]`。前 12 字节的种子、步号、座位、专家动作、风格和净分均不入网。对手暗牌和牌山分布单独保存在本地 `oracle/`，不随本次训练包上传。
- 模型输出 `logits[B,171]`、`value[B,1]`、`embedding[B,128]`。推理后由引擎重新核验动作。监督收益标签取本座整局实际净分，评估不同切牌的期望收益时还需从公开信息重采未知牌，避免沿用真实未来摸牌。

## 工作区与复现

交接时分支为 `main`，基线为 `e4981dc746eae520821aafbcb3ebeeef6a8f7192`。**本轮成果尚未提交，单独拉取远程分支会缺少这些修改。** 本机直接保留当前工作区。换机时可在该基线的干净副本根目录解压[增量源码包](build/nanikiru/handoff/M1.5-source-e4981dc.zip)，保留相对路径。已有本地修改时先解压到独立目录进行比较。

增量包包含本轮修改的四个已跟踪文件、M1 新增代码与测试、文档、Colab 模板、早期何切代码与旧题库。包内没有 Git 历史、依赖、环境配置、个人 IDE 设置或 `build/`。训练 ZIP 和配套笔记本需另存，换机训练无需传输 Oracle。源码包与训练包都位于被 Git 忽略的 `build/`，清理构建产物前请先备份。

使用 PowerShell 7、Node.js 24 和 npm 11。中文文档、代码与注释均使用 UTF-8 无 BOM。新副本先执行 `npm install`。本机上次 `npm run lint`、103 项测试和生产构建均通过，Firebase 与 Three.js 的大包警告仍存在。

```powershell
git status --short --branch
$env:TEAHOUSE_STORE_PATH = "$PWD\build\m15-regression\test-users.json"
npm run lint
npm test
npm run build
```

已有数据时只需检查文件，不必重跑百万局。需要本地复核分片时使用 Python 3.11 以上版本和 NumPy。此电脑已验证的解释器如下。

```powershell
$env:PYTHONUTF8 = "1"
$python = "$env:USERPROFILE\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
Get-FileHash -Algorithm SHA256 -LiteralPath 'build/nanikiru/colab/M15-Gen0-100000.zip'
& $python -B training/colab/dataset.py build/nanikiru/m15-100000-20261223 --oracle
```

仅在数据缺失或需要重建时按[复现步骤](training/colab/README.md)导出和打包。修改动作协议、特征或专家逻辑时同步更新版本并使用新的数据目录，避免复用旧断点。按用户要求，本地不安装 CUDA 或 PyTorch，不落盘大规模未压缩全量牌谱。扩大模拟规模、发布新版题库和替换真人陪打策略分别验收。

## 给下一位接手者

> 请先读根目录 HANDOFF.md 和 ARCHITECTURE.md，保留当前未提交工作。M1.5 本地验收已完成，先确认已有的 Colab 冒烟日志或 Gen1-return.zip。有回传包就核对摘要、验证指标和真实推理接口。没有回传包时从配套笔记本的冒烟测试继续。如果用户指定先做题库，切到 M1.4，先交付 20 道独立样题供抽检。不要重复跑百万局或覆盖旧题库。
