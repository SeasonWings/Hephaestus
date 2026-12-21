<p align="center">
  <img src="hephaestus/assets/icon.png" width="128" height="128" alt="Hephaestus 企鹅图标">
</p>

# Hephaestus

Hephaestus 将固定视角的 CHUNITHM 谱面确认视频转为可编辑的 Umiguri Chart v9（UGC v9）草稿，并从原视频提取配套音频。Windows 桌面端可以同步查看原片和展开轨道，修正键面、长条连接、AIR 高度和节拍后再导出。

随附模型在本机 CPU 上运行。转录只需要视频，无需联网或提供游戏目录、参考谱面和独立音源。所有导出均标记为待复核。

## 快速开始

- **Windows 便携版**　解压完整目录，双击 `Hephaestus.exe`。保留同目录的 `_internal/`。
- **从源码运行**　在 Windows x64 上安装 uv，然后在仓库根目录执行以下 PowerShell 命令。uv 会选用 Python 3.13，并按锁文件安装依赖。[uv 安装说明](https://docs.astral.sh/uv/getting-started/installation/)

~~~powershell
uv sync --frozen --python 3.13 --link-mode copy
$py = '.\.venv\Scripts\python.exe'
& $py -m hephaestus
~~~

## 导入、校对与导出

1. 拖入单曲 `MP4`、`MKV` 或 `WebM`。建议用无操作的 16:9 固定视角确认视频，保留完整轨道、判定线、曲目信息和判定计数，分辨率以 720p 以上为宜。建议关闭镜像。若画面已镜像，谱面会按所见方向输出。
2. 在左侧打开「待复核」，点击条目跳转到对应时间。在中栏选择「识别轨迹」看 HOLD、SLIDE、AIR 等连线，或用「俯视校对」比较 SLIDE 边界与原片。出现越界候选时，可切换 48 列视图。
3. 点选键面，在右侧修改键型、列位、宽度、过线时间和 AIR。AIR-SLIDE 高度可逐节点调整。修改后点击「应用修改」，再用「重新检查连接」复核归属。导出前核对曲名、难度、等级、BPM、首拍和音画偏移。偏移为正表示画面过线晚于对应的音频拍点。
4. 点击「导出 UGC」，选择上级目录。程序新建输出目录。可在支持 UGC v9 的工具中继续编辑，或在 HITOMIRI 中检查回放。

重叠长条、遮挡、镜头外分支、非标准 AIR 高度、变速和倒流片段适合逐段核对。装饰线和 AIR-CRUSH 各有独立导出开关。HUD 计数可以辅助找漏键，仍需对照节点的时间、宽度和归属。

| 输出 | 用途 |
| --- | --- |
| `chart.ugc` | UGC v9 谱面草稿。音频引用使用相对路径。 |
| `audio.wav` | 48 kHz 双声道内录混音，按谱面零点对齐，保留录入的效果音。视频无音轨时省略。 |
| `analysis.json` | 工程文件，包含原视频路径和哈希、识别与编辑标记、节拍、导出选项和复核事项。 |
| `track.png` | 地面和空中轨道的展开缓存。 |
| `motion.npz` | 有多帧数据时保存的色彩、计数与展开缓存。 |

重新打开 `analysis.json` 时，保留同目录的缓存，并让原片仍可从工程记录的路径找到。打开旧工程会保留已保存的标记和导出选项。想用新版识别时，重新导入原视频即可生成新的工程。

## 命令行

把示例中的 `capture.mp4` 换成自己的视频。`--out` 接受新目录或空目录。

~~~powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m hephaestus .\capture.mp4 --out .\outputs\capture-review
& $py -m hephaestus --help
~~~

便携版在同样的参数前加 `--cli`，例如 `.\Hephaestus.exe --cli .\capture.mp4 --out .\capture-review`。也可传入已保存的 `analysis.json` 重新导出。

- `--bpm`、`--downbeat`、`--lag-ms` 可为新分析指定恒定 BPM、小节首拍过线时刻（秒）和音画偏移（毫秒）。
- `--hitomiri` 在检测到动画周期时同步上箭头，并收窄无输入回放中的 AIR-SLIDE 亮带。加 `--keep-air-width` 保留原宽度。`--no-traces` 和 `--no-crush` 可分别省略装饰线与 AIR-CRUSH。
- `--validator` 可指向自行安装的 `PenguinTools.CLI.exe`。若已配置到 `PATH`，程序会自动发现它，并将 UGC 结构检查结果写入 `analysis.json`。

## 开发

在仓库根目录运行最相关的测试。下面的示例覆盖校对界面。Windows 打包命令会生成 `dist/v<版本>/Hephaestus/`，可从中直接启动程序。

~~~powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m pytest -q tests/test_review.py
.\build.ps1
~~~

在 GitHub Actions 中手动运行 `Build Windows`，即可构建所选分支的 Windows x64 便携包。构建成功后可在运行页面下载对应版本的产物。[构建工作流](.github/workflows/build.yml)

- 识别主流程和工程读写在 `hephaestus/project.py`，UGC 编码在 `hephaestus/ugc.py`。早期技术设计见 [Hephaestus 技术规格书](Hephaestus-技术规格书.md)。
- `tools/` 提供素材核验、训练和评测工具。需要下载或训练时，可在同步依赖时加 `--group media` 或 `--group train`，再用对应脚本的 `--help` 查看参数。运行转录器直接使用 `hephaestus/models/` 中随附的权重。
- 需要对照 HITOMIRI 回放与参考 C2S 时，使用 [HITOMIRI 验证工具说明](tools/hitomiri/README.md)。
- 仓库协作与针对性验证见 [AGENTS.md](AGENTS.md)。

## 许可与素材

项目采用 MIT + NO CLAUDE License（MITNC-1.0）。上游将其归类为源码可见许可，具体权利与限制见许可证正文。[LICENSE](LICENSE)

使用自己拥有或获准使用的内录、音频和参考谱面。Windows 构建包的 `ThirdParty/` 收录随包运行库的版本和许可声明。第三方许可正文随仓库提供。[notices/](notices/)
