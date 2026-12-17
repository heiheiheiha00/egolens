# EgoLens · 拾迹

EgoLens 帮助用户从第一人称录像中找回一段经历。用户可以点选物体、询问它在某一时刻的状态，再点击回答附带的证据回放画面或同期原声。

[项目主页](https://egolens.top/) · [代码导读](docs/ARCHITECTURE.md) · [运行环境](docs/ENVIRONMENTS.md) · [视频与索引](docs/DATA.md) · [项目页部署](docs/DEPLOYMENT.md)

## 快速预览

在本项目根目录打开终端，使用 Python 3.10 或更新版本。静态预览只读取 `site/` 内的页面和预录演示，无需 GPU、模型权重或 API 密钥。启动后打开终端打印的地址，按 Ctrl+C 结束。

**Windows PowerShell**

```powershell
$env:PYTHONPATH = "src"
python -m egolens site
```

**Linux 和 macOS**

```bash
export PYTHONPATH=src
python -m egolens site
```

## 本地测试

保留上述 `PYTHONPATH` 设置，在根目录执行以下命令。测试用临时 SQLite 数据库、模拟向量和本地文件检查时间范围、检索、会话隔离、记忆修订及命令行分发。测试不调用推理服务。

```bash
python -m unittest discover -s tests -v
```

其中 3 项混合检索测试依赖 NumPy。未安装时会标记为跳过。安装 API 环境中的 NumPy 或执行 `python -m pip install numpy` 即可运行全部 17 项。

## 用自己的视频提问

完整推理在 Linux 上运行。API、视觉和跟踪使用独立的 Python 环境。各环境所需依赖、显卡与权重配置见[环境说明](docs/ENVIRONMENTS.md)。

1. 在项目根目录复制两份配置模板。将本地路径、服务地址、设备和模型权重写入 `config.local.json`。将 `DEEPSEEK_API_KEY` 与可选的 `DEMO_ACCESS_TOKEN` 写入 `.env`。
2. 激活 API 环境，在 `media_roots` 允许的目录准备视频。以下示例使用 `data/videos/example.mp4`。
3. 先启动视觉服务。等 `status` 显示 `visual ready` 后再导入视频。

```bash
cp config.example.json config.local.json
cp .env.example .env
# 编辑这两个文件，按环境说明安装各服务依赖，再继续
python -m egolens start --services visual
python -m egolens status --services visual
```

```bash
python -m egolens ingest data/videos/example.mp4 --day DAY1 --start 12000000
python -m egolens doctor
python -m egolens start --services tracker web
python -m egolens status
```

`ingest` 按时间生成画面索引。已配置音频环境时可追加 `--transcribe` 导入语音。`doctor` 检查配置、工具和索引。已有工作台进程时，请在索引更新后重启 web 服务。

在配置的 Web 服务地址后加 `/demo/` 进入工作台。选择视频并固定一帧，点击或框选目标，确认跟踪结果，然后提问。点击回答中的证据即可跳转到原片。推理会使用配置的模型与文本接口，结束时执行 `python -m egolens stop`。

## 目录与提交内容

| 路径 | 用途 |
| --- | --- |
| `src/egolens/core/` | 问题解析、混合检索、补看决策与带来源的会话记忆 |
| `src/egolens/vision/`、`audio/` | 原片采样、目标近景、语音识别与时间对齐 |
| `src/egolens/services/` | Qwen2.5-VL 和 SAM 2.1 推理进程 |
| `src/egolens/web/` | 私有工作台和媒体回放接口 |
| `src/egolens/cli.py`、`control.py`、`ingest.py` | 命令、服务控制与数据导入 |
| `site/`、`tools/` | 项目主页、预录演示及预览和发布工具 |
| `tests/` | 无需 GPU 的回归测试 |
| `requirements/`、`docs/`、`deploy/` | 环境依赖、说明和部署示例 |

本仓库包含推理代码、工作台、静态项目页和测试。模型权重、原始数据集、训练与批量评测程序、密钥、个人会话及缓存单独管理。当前工作台以所选录像为问答范围，长时遮挡后可通过重新标记修正目标轨迹。

## 基础工作与素材

- [EgoLife / EgoRAG](https://github.com/EvolvingLMMs-Lab/EgoLife) 提供第一人称视频研究基础。
- [SAM 2](https://github.com/facebookresearch/sam2)、[Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL) 分别负责目标跟踪与画面理解。
- [OpenCLIP](https://github.com/mlfoundations/open_clip)、[Whisper](https://github.com/openai/whisper)、[Silero VAD](https://github.com/snakers4/silero-vad) 用于语义匹配与语音处理。

模型、代码和演示素材各自的使用条件见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。项目原始代码尚未指定统一发布许可证。
