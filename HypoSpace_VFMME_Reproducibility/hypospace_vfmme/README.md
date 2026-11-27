# HypoSpace · VF-MME V2.2 完整复现指南

**版本：冻结的正式实验版（standard）｜平台：Windows PowerShell 为主｜2026-11**

本指南让第三方从零开始复现原实验，并在不调用 LLM 的情况下独立核对原始结果。工程不需要 GPU，不需要训练模型。不要使用之前 V1、V2、V2.1 的补丁；本包已经包含最终版本。

## 1. 下载材料与复现边界

需要从交付消息下载以下文件，建议放到 `Downloads`：

| 文件 | 用途 |
|---|---|
| `HypoSpace_VFMME_Reproducibility.zip` | 干净工程，冻结代码、原始三个数据集、测试、离线审计与可视化脚本 |
| `HypoSpace_reference_evidence.zip` | 原始正式实验压缩包 `validation_standard.zip`、离线审计结果、日志及参考图；仅用于证据核验，不是新实验的输入 |
| `HypoSpace_Reproduction_Guide.md` | 本指南；可用 VS Code、Typora 或任意文本编辑器打开 |
| `HypoSpace_Research_Analysis.md` | 理论、实验结果、可视化建议及报告写法 |

**两种复现不同：**（A）重新调用 DeepSeek，独立重复整个实验；（B）复用原实验的原始输出，精确重算统计、评分与停止回放。A 的分数不保证逐次相同：API 未传 provider seed，模型服务可能更新，输出具有随机性；B 应在相容依赖版本下得到一致或舍入误差范围内的结果。

原实验的10个核心源码和3个数据集逐字节 SHA-256 已与原 manifest 核对。官方仓库固定 commit `c69e9318577b34b5b896996571aefd4ba6053f58`，而非最新 main。原始 Windows 终端记录 Python 3.14；原环境完整 pip freeze 未保存。交付的 `requirements-tested.txt` 是本次重构验证的 Python 3.13 环境版本，并非原环境的精确锁文件。当前交付环境无法下载 GitHub 或发起真实 DeepSeek API，故完整在线三任务复跑由复现者执行；Boolean 真实记录的离线回放和20项测试已完成。

## 2. 安装基础软件

安装 Python 3.13（也可尝试原实验 Python 3.14）和 Git for Windows。官方入口：https://www.python.org/downloads/windows/ 与 https://git-scm.com/download/win 。安装时确保 Python launcher 和 Git 在 PATH 中。使用 Windows Terminal 或 PowerShell。

```powershell
py -0p
py -3.13 --version
git --version
```

以下假设下载目录为 `$HOME\Downloads`，项目工作目录为 `D:\HypoSpace_Reproduction`。没有 D 盘时可改为自己的目录。每段命令在 PowerShell 中执行，反引号是 PowerShell 换行符，不是 Linux 的反斜杠。

## 3. 解压工程、配置环境

```powershell
New-Item -ItemType Directory -Force D:\HypoSpace_Reproduction
Set-Location D:\HypoSpace_Reproduction
Expand-Archive -Path "$HOME\Downloads\HypoSpace_VFMME_Reproducibility.zip" -DestinationPath .
Set-Location .\hypospace_vfmme
Get-ChildItem
```

确保当前目录包含 `validate_serial.py`、`run_api.py`、`data` 和 `provenance`。不要覆盖旧项目，也不要把旧结果移入新实验输出目录。

```powershell
py -3.13 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python --version
python -m pip install --upgrade pip
python -m pip install -r requirements-tested.txt
python -m pip check
```

如果系统没有 `py` launcher，可用已确认版本的 `python -m venv .venv`。如果不想激活环境，将后续 `python` 改成 `.\.venv\Scripts\python.exe`。若固定依赖无法安装，可改用 `requirements.txt`，但必须记录实际版本，并重新测试；不应声称完全相同的环境。

记录本次环境：

```powershell
New-Item -ItemType Directory -Force reproduction_info
python --version | Out-File .\reproduction_info\python_version.txt
python -m pip freeze | Out-File .\reproduction_info\pip_freeze.txt
python verify_reproduction.py
python -m unittest test_project test_v2 test_stopping test_serial -v
```

预期 `PASS: 10 frozen source hashes + 3 original dataset hashes`、`Ran 20 tests ... OK`。上述步骤不需要 API 或官方仓库。不要修改冻结核心文件，否则 manifest 校验会失败。

## 4. 获取与锁定官方 HypoSpace 仓库

正式在线运行需要原始三个域的官方代码。工程中 `offline_upstream/boolean` 是用户上传的实际 Boolean 源码快照，仅供无 GitHub 网络时做离线 Boolean 验证；不是完整三域仓库。请从官方 GitHub 下载完整仓库（遵循上游许可与引用要求）。

```powershell
git -c core.autocrlf=false clone https://github.com/CTT-Pavilion/_HypoSpace.git upstream
git -C upstream checkout --detach c69e9318577b34b5b896996571aefd4ba6053f58
git -C upstream rev-parse HEAD
python verify_reproduction.py --upstream upstream
```

应返回上面的固定 commit，并检查 Git 跟踪文件未改动、Boolean 源码与已上传快照一致（LF 归一化）。如果 commit 无法获取，不要悄悄使用最新版：记录障碍，向原作者或实验负责人索取该 commit 的完整官方仓库。离线 Boolean 审计仍可使用内置快照完成。若官方代码 import 缺少依赖，安装对应依赖并记录 `pip freeze`；不修改算法或验证器以“绕过”错误。

**不要重新生成数据集。** 原始 `data/boolean.json`、`data/causal.json`、`data/3d.json` 已随工程附带，且哈希与原实验一致。数据分别包含80个 Boolean 观测实例、61个 Causal 观测实例、84个 Voxel 观测实例。3D 文件内有生成时间字段，重新生成可能改变哈希，即使数学问题相同。

## 5. 无 API 的预检（建议必做）

```powershell
python validate_serial.py --profile standard --out results/validation_standard --dry-run
python validate_serial.py --profile standard --out results/validation_standard --audit-only
```

`dry-run` 仅输出计划，`audit-only` 创建 manifest 并核查官方数据与验证器。正常计划为：

| 阶段 | 实例 × seeds × 方法 × 预算 | 候选数 |
|---|---|---:|
| 01 Boolean | 10 × 3 × 5 × 48 | 7,200 |
| 02 calibration | 复用 Uniform trace + 640 个合成场景 | 0 |
| 03 stopping | 6 × 2 × 1 × 192 | 2,304 |
| 04 Causal | 5 × 2 × 4 × 48 | 1,920 |
| 05 Voxel | 5 × 2 × 4 × 48 | 1,920 |
| 合计 | 242 个 method-instance-seed run | 13,344 |

标准实验预期 Boolean audit 返回 `REVIEW`，Causal/3D 返回 `PASS_CHECKS_ONLY`。已知 Boolean NOR 深度和枚举空间不一致；程序不会修改官方答案，也不会把 REVIEW 当作成功证明。若出现 `FAIL`，先排查数据、commit 或依赖，不应绕过。因为 `audit-only` 会创建 manifest，后续正式启动使用 `--resume`。

## 6. 配置 DeepSeek API（真实在线实验）

复现者在 https://platform.deepseek.com/ 申请自己的 API Key，并确保额度足够。不要把密钥发给项目负责人或写入脚本、压缩包、日志或 Git。

在运行实验的**同一个** PowerShell 窗口内设置环境变量（以下方式输入不回显）：

```powershell
$secret = Read-Host 'DeepSeek API Key' -AsSecureString
$ptr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secret)
try { $env:OPENAI_API_KEY = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($ptr) }
finally { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($ptr) }
Remove-Variable secret,ptr
```

项目使用 OpenAI-compatible REST 接口，环境变量名虽为 `OPENAI_API_KEY`，值应是 DeepSeek 密钥。连接检查：

```powershell
Invoke-RestMethod -Method Get -Uri 'https://api.deepseek.com/models' -Headers @{ Authorization = "Bearer $env:OPENAI_API_KEY" }
```

确认服务仍支持 `deepseek-flash`。若模型不可用，不要替换为另一模型后声称原模型复现；新模型实验需单独输出目录、注明模型及差异。

默认配置来自原 manifest：`deepseek-flash`、`https://api.deepseek.com`、Thinking disabled、temperature=1.0、max_tokens=512、timeout=180s、warmup=1、beta=0.5、tau=8。seed 仅控制测试选择/方法顺序和控制器，不保证 API 的随机输出可控。保持原始 max_tokens 和截断规则是为了复现而不是追求更高分。

### 6.1 可选：先运行小规模真实冒烟测试

```powershell
python run_api.py --task boolean --dataset data/boolean.json `
    --model deepseek-flash --base-url https://api.deepseek.com `
    --thinking disabled --temperature 1.0 --max-tokens 512 --timeout 180 `
    --instances 1 --instance-seed 33550337 --exclude-indices 55 66 `
    --budget 12 --warmup 1 --seeds 43 --methods structure_uniform `
    --out results/smoke
```

该命令新增12次候选请求，不是标准实验的组成部分。确认返回 `RR=... VR=... draws=12/12` 且生成 `summary.json`。或者使用 `python validate_serial.py --profile pilot --out results/validation_pilot` 串行检查全部任务；pilot 计划1128次候选请求，统计规模不同，不是正式结果。

## 7. 一键运行完整正式实验

```powershell
python validate_serial.py --profile standard --out results/validation_standard --resume
```

不必逐个运行阶段，脚本会依次执行审计、Boolean 主实验、估计器验证、停止消融、Causal、Voxel 和最终报告。原实验记录为13,344条已保存候选、9,249,274 Tokens（含输入及输出）。本次真实成本依服务计费和随机输出而定；这不是费用保证，也不包含可能发生的未保存/超时请求费用。确保有足够额度、网络稳定，并接通电源。不要同时开第二个相同输出路径的实验进程。

在电源接通时，可禁用睡眠/休眠（按个人需要修改，实验后恢复原设置）：

```powershell
powercfg /change standby-timeout-ac 0
powercfg /change hibernate-timeout-ac 0
```

屏幕关闭/锁屏本身不影响 API 请求；睡眠、关机、网络中断可能导致超时。

### 7.1 中断恢复

本工程刻意采用 Fail-Fast：请求超时或 HTTP 错误时停止，已保存的 trace 不丢弃。先确认原进程退出，检查网络和 API 额度，然后在相同项目目录、相同 API 配置、相同输出路径重跑：

```powershell
python validate_serial.py --profile standard --out results/validation_standard --resume
```

已保存的请求会重建控制器状态，不再发送；未保存的最后一个请求可能重新发送并产生额外费用。如果 manifest 不匹配，检查是否改变代码、数据、commit、输出目录或参数，不能编辑 manifest 来强制恢复。若搬迁项目，原 manifest 的绝对路径可能不匹配，最好在原路径恢复或使用独立的新输出目录。原参考实验的 manifest 不能拿来续跑新的实验。

## 8. 实时进度与结果查询

另开一个 PowerShell，进入项目目录并激活环境，然后运行（只读、不调用 API）：

```powershell
python verify_reproduction.py --progress results/validation_standard
Get-Content .\results\validation_standard\progress.json
```

结束时 `state=complete`，各阶段 saved draws 与预算相同。终端 `stop=budget_exhausted` 意味固定预算用完；即使 shadow stop 已触发，也不会在正式对比中提前停止。完整报告：

```powershell
Get-Content .\results\validation_standard\validation_report.json
Get-Content .\results\validation_standard\01_boolean\summary.json
Import-Csv .\results\validation_standard\01_boolean\paired_comparison.csv | Format-Table -AutoSize
Get-Content .\results\validation_standard\04_causal\summary.json
Get-Content .\results\validation_standard\05_voxel\summary.json
Import-Csv .\results\validation_standard\02_calibration\real_calibration_summary.csv | Format-Table -AutoSize
Import-Csv .\results\validation_standard\02_calibration\synthetic\summary.csv | Where-Object scenario -eq ALL | Format-Table -AutoSize
Import-Csv .\results\validation_standard\03_stopping\stop_ablation_summary.csv | Format-Table -AutoSize
```

`PROVISIONAL_SCORING_REVIEW_REQUIRED` 是预期原始报告状态，表示执行完成、评分一致性待解释。它不是运行失败，也不是官方 Runner 等价性认证。应保留原始结果和审计结论。

### 8.1 输出目录

```text
results/validation_standard/
  manifest.json                     # 运行配置及核心/数据 SHA-256
  progress.json                     # 阶段状态
  audit/                            # 四个审计文件及选中实例
  01_boolean/                       # 150 runs、原始 traces、汇总、CI
  02_calibration/                   # 实际与合成估计误差
  03_stopping/                      # 12 runs、停止消融
  04_causal/                        # 40 runs
  05_voxel/                         # 40 runs
  validation_report.json
```

每个在线阶段的 `traces/*.json` 保存每次原始输出、使用的生成器、canonical key、有效性、估计值、token usage、prompt hash、停止诊断等。`results.json` 为每组实验结果与 Recovery 曲线，`results.csv` 便于表格处理，`summary.json` 为方法均值，`paired_comparison.csv` 是按实例聚类的配对 Bootstrap。原始 reference trace 不包含重建的完整 prompt 文本，只有哈希。

## 9. 不调用 API：核验原始参考结果与离线评分审计

如果只想核验我们已完成的实验，可直接从本节开始（在第3步环境配置后即可；完整官方仓库可选）。将参考证据包解压到独立目录：

```powershell
New-Item -ItemType Directory -Force .\reference
Expand-Archive -Path "$HOME\Downloads\HypoSpace_reference_evidence.zip" -DestinationPath .\reference
python verify_reproduction.py --archive .\reference\validation_standard.zip
```

应显示 `242 runs; 13344 saved draws; 9249274 total tokens`。它核查原 manifest、数据/代码哈希、选中实例、预算、trace、Validity、token 及结果一致性，不发 API。若是新复跑的 standard archive，同样检查结构、配置与计数，但 Tokens 和 RR 可能不同。

### 9.1 复用原始表达式进行三种评分

已 clone 固定上游的情况下：

```powershell
New-Item -ItemType Directory -Force .\results\offline_reference
python replay_boolean_audit.py --upstream upstream --dataset data/boolean.json `
    --archive .\reference\validation_standard.zip `
    --out .\results\offline_reference\boolean_offline_replay.json |
    Tee-Object -FilePath .\results\offline_reference\audit_log.txt
```

无法下载 GitHub 时，仅 Boolean 离线审计可使用上传的源码快照：

```powershell
python replay_boolean_audit.py --upstream offline_upstream --dataset data/boolean.json `
    --archive .\reference\validation_standard.zip `
    --out .\results\offline_reference\boolean_offline_replay.json
```

预期：`hash match True`；`enum 65 65`；`key set matches 65 65 0 0`；`instance gold mismatch 0`；9,504条 Boolean 输出、162 runs。原始评分 / 官方函数回放 / 枚举诊断三种口径分别比较。Plain / VF-MME 平均 RR 应约为22.28%/29.10%、22.70%/29.22%、24.07%/36.68%。以原始评分为主；后两者只是同批输出的鲁棒性分析。未修复在线验证器、未重跑调度器、未新增 LLM 输出，不能把36.68%当作新的在线算法成绩。

若要对自己新复跑的实验进行同样审计，先压缩自己新结果：

```powershell
Compress-Archive -Path .\results\validation_standard -DestinationPath .\validation_reproduced.zip -Force
python verify_reproduction.py --archive .\validation_reproduced.zip
python replay_boolean_audit.py --upstream upstream --dataset data/boolean.json `
    --archive .\validation_reproduced.zip --out .\results\offline_reference\new_online_replay.json
```

## 10. 不调用 API：复算统计、估计器、停止消融

以下先解压原始参考实验到 `reference`，不修改原始 ZIP。结果写入独立目录。

```powershell
Expand-Archive -Path .\reference\validation_standard.zip -DestinationPath .\reference -Force
New-Item -ItemType Directory -Force .\results\offline_reference
python analyze_api.py .\reference\validation_standard\01_boolean\results.json `
    --target structure_vfmme --out .\results\offline_reference\boolean_paired.csv
python analyze_api.py .\reference\validation_standard\04_causal\results.json `
    --target vfmme --out .\results\offline_reference\causal_paired.csv
python analyze_api.py .\reference\validation_standard\05_voxel\results.json `
    --target vfmme --out .\results\offline_reference\voxel_paired.csv
python serial_metrics.py calibration .\reference\validation_standard\01_boolean `
    --out .\results\offline_reference\real_calibration
python calibrate.py --seeds 80 --start-seed 2000 --budget 120 `
    --out .\results\offline_reference\synthetic
python serial_metrics.py stop .\reference\validation_standard\03_stopping `
    --out .\results\offline_reference\stopping
```

这些命令复算正式实验中同样的统计流程。合成实验使用8种分布 × 80 seeds（2000–2079），而真实 calibration 和 stop 使用已有 API trace。合成数据不是 LLM 真实 benchmark。停止消融是固定轨迹上的反事实停止，不等价于实际节省费用；原实验仍完成全部192次每组请求。

## 11. 生成图表（可选）

```powershell
python -m pip install matplotlib==3.10.8
python plot_results.py --results .\reference\validation_standard `
    --replay .\results\offline_reference\boolean_offline_replay.json `
    --out .\figures\reference
explorer .\figures\reference
```

若绘制新实验，把 `--results` 替换为 `results/validation_standard`，`--replay` 替换为相应新实验离线回放 JSON；二者必须来自同一批输出。没有 replay 文件时省略 `--replay`。脚本生成三域 Recovery 曲线、三域配对 CI、合成与真实误差、停止成本权衡、评分鲁棒性图。图表为实际文件数据生成，不含示意或预测结果。研究分析文档给出展示顺序和解读。

## 12. 打包交付复现结果

```powershell
Compress-Archive -Path .\results\validation_standard -DestinationPath .\validation_reproduced.zip -Force
Compress-Archive -Path .\results\offline_reference,.\reproduction_info -DestinationPath .\offline_reproduced.zip -Force
```

提交 ZIP、新实验 manifest、环境记录；不要提交 API Key、`.venv`、密钥文件。需要分享图表时另打包 `figures`。退出后可清除当前终端的密钥：`Remove-Item Env:OPENAI_API_KEY`。

## 13. Linux/macOS 简要对应命令

在拥有 Python 3.13、Git 和 unzip 的机器上（安装方式随系统而异）：

```bash
unzip HypoSpace_VFMME_Reproducibility.zip
cd hypospace_vfmme
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-tested.txt
git -c core.autocrlf=false clone https://github.com/CTT-Pavilion/_HypoSpace.git upstream
git -C upstream checkout --detach c69e9318577b34b5b896996571aefd4ba6053f58
python verify_reproduction.py --upstream upstream
python -m unittest test_project test_v2 test_stopping test_serial -v
python validate_serial.py --profile standard --out results/validation_standard --audit-only
read -rs OPENAI_API_KEY; export OPENAI_API_KEY; echo
python validate_serial.py --profile standard --out results/validation_standard --resume
```

参考证据解压后，其余 Python 命令与 Windows 相同，使用 `/` 路径、`\` 续行或单行。原实验环境为 Windows；Linux 上的完整真实 API 复跑未验证。

## 14. 复现验收清单

- 核心代码、原数据哈希通过；官方 commit 固定且 tracked files clean。
- 20项本地测试通过；标准计划13,344候选、242 runs；选中实例与原实验一致。
- API 模型、温度、输出限制、预算、随机种子与原 manifest 一致；新结果单独保存。
- 各阶段执行完成；统计、trace 和 token accounting 可核验；审计状态如实保留。
- 原始参考输出离线回放得到相同评分及审计结果（小数舍入允许差异）。新在线结果需重新报告 CI，不要求精确重复原分数。
- 区分原始官方兼容评分、官方函数回放、枚举诊断；区分反事实节省和实际停止。不能把工程复现等同于严格官方 Runner 等价性。

**参考来源：** HypoSpace 论文 https://proceedings.mlr.press/v306/chen26bz.html；官方代码 https://github.com/CTT-Pavilion/_HypoSpace；本包 `provenance/original_manifest.json` 和原始 `validation_standard.zip` 是此次实验配置与实测结果的依据。
