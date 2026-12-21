# Hephaestus 协作指南

Hephaestus 从固定视角的 CHUNITHM 内录生成 UGC v9 草稿。日常运行与测试以 Windows x64、CPython 3.13 和 `uv.lock` 为基准。

## 入口与分工

| 范围 | 入口 |
| --- | --- |
| 命令行和桌面端 | `hephaestus/__main__.py` 接收视频或已保存的工程。`desktop.py` 是 Windows 打包入口。`hephaestus/studio.py`、`views.py` 和 `player.py` 负责校对、轨道显示与播放。 |
| 分析与工程 | `hephaestus/project.py` 编排识别、连接、重开和导出。`media.py` 读取音视频，`projection.py` 展开轨道，`rhythm.py` 处理拍点与时间转换。 |
| 谱面与对照 | `hephaestus/ugc.py` 序列化 UGC v9。`tools/` 包含可选的数据准备、训练和评测。`tools/hitomiri/` 用于本机播放器对照。 |
| Windows 包 | `build.ps1` 从 `hephaestus/assets/icon.png` 生成 EXE 图标，并随包收集界面资源、模型和第三方声明。README 使用同一张 PNG。 |

## 实现边界

- 保持改动小而完整。沿用现有数据结构、入口和错误处理，在拥有输入的边界做校验。检查已有的本地改动，保留用户工作。
- 新转录使用原视频和随附模型。训练、素材获取与 Unity 对照通过独立工具运行。使用有权使用的素材，参考谱和游戏目录按只读处理。把本机素材、生成工程、训练缓存和二进制构建留在已忽略的目录中。
- 保持旧 `analysis.json` 和缓存可重开，保留人工标记、时间精度与导出选项。涉及写入时遵守新目录或空目录的导出契约，保护源视频和已有工程。
- 将媒体 PTS、视频中的过线秒数和 UGC tick 按现有转换关系处理。改动长条或 AIR 时检查头尾、判定点、无判定控制点、宽度、高度和越界坐标，再核对序列化后的结果。
- 默认在本地工作。`main` 是发布基线。推送和发布以本次任务的明确授权为准。

## 按影响范围验证

~~~powershell
uv sync --frozen --python 3.13 --link-mode copy
$py = '.\.venv\Scripts\python.exe'
& $py -m hephaestus --help
& $py -m pytest -q tests/test_review.py
~~~

- 文档改动检查差异、相对链接和示例参数。界面改动先跑 `tests/test_review.py`。
- 时间、连接和导出改动，先从 `tests/test_transcription.py`、`tests/test_paths.py`、`tests/test_trajectories.py` 中选受影响的测试。复用已有的合成数据和临时目录，只有现有覆盖会漏掉具体回归时才新增断言。
- 资源或打包改动用 `build.ps1` 检查生成的 Windows 包。若任务需要实机画面，使用自己的素材运行对照工具。[HITOMIRI 对照说明](tools/hitomiri/README.md)
- 仅在任务要求或改动跨多个入口且定向测试不足以覆盖时运行全套测试。交付时列出实际执行的验证和仍待验证的项。
