> 本项目已整合到 [ai-video-tools](https://github.com/jiawen-w/ai-video-tools/tree/main/viral-mashup)。新版请从该仓库获取，本仓库已归档保留原有版本。

# 🎬 viral_mashup — 抄爆款自动剪辑

给一条参考视频（爆款/你自己剪过的成片）+ 一个你自己的素材库，本地自动完成拆镜头、匹配素材、配音、出剪映草稿，产出一份可以直接在剪映里打开精修的草稿，不用一帧一帧手动对时间轴。

思路来自 [@xilo2991 分享的 Codex 自动化剪辑工作流](https://x.com/xilo2991/status/2073752063591473242)，这里做成不依赖任何 Agent 循环的本地一次性脚本，全程不需要任何 AI/API key。

工作原理：

- **拆镜头**：`scenedetect` 场景分割 + 关键帧截图，`mlx-whisper` 转写台词并按时间对齐到每个镜头，自动判断这条参考视频有没有人声
- **匹配素材**：不是语义匹配，是纯视觉特征匹配（HSV 颜色直方图 + 感知哈希），跟原文说的「颜色、亮度、构图」对得上。同一素材不能在相邻镜头里扎堆出现，分数不够就标成缺素材交给人工补，不硬凑
- **生成配音**：有人声台词的镜头用 Edge-TTS 免费配音，配音比原镜头长就把镜头拉长对齐，不截断配音
- **出剪映草稿**：用开源库 `pyJianYingDraft` 拼草稿，避开了手写草稿 JSON 的内容 ID / 元数据 ID / 根索引 ID 冲突这些坑

## 安装

```bash
brew install ffmpeg                      # 系统依赖
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

需要本机装有剪映专业版（草稿会直接写进剪映的草稿目录）。`mlx-whisper` 走 Apple Silicon GPU 加速，是 macOS 专用；其他平台需要把转写部分换成 `faster-whisper`，剪映草稿目录（`DRAFTS_ROOT`）也需要按你系统上的实际路径改。

## 用法

```bash
.venv/bin/python viral_mashup.py 参考视频.mp4
# 不带参数会交互式提示输入路径
```

先把你的素材（图片/视频）放进 `assets/` 目录，或者用 `--asset-dir` 指定别的素材库位置：

```bash
.venv/bin/python viral_mashup.py 参考视频.mp4 --asset-dir 我的素材库/ --project-name 带货示例
```

跑完直接打开剪映专业版就能看到生成的草稿。打开后建议检查：草稿能不能正常打开、素材是不是都能正常显示、时间轴和字幕对不对、配音和画面是不是同步。

### 全部参数

| 参数 | 说明 |
|------|------|
| `video` | 参考视频路径，不填则交互式提示输入 |
| `--asset-dir` | 素材库目录，默认 `assets/` |
| `--project-name` | 草稿名称，默认 `日期_参考视频文件名` |
| `--whisper-model` | 转写模型：`small` / `medium`(默认) / `large` |

## 产出

跑一次的中间产物都留在 `work/<project-name>/`，方便复查每一步的结果，重跑会复用已有的文件（删掉对应文件可以强制重跑某一步）：

```
recipe.json          镜头拆解结果（时间区间、关键帧、台词）
fragment_plan.json   每个镜头的素材需求
matches.json         素材匹配结果（分数、是否降级匹配、是否缺素材）
matched/             复制（不是移动）进来的匹配素材
voiceover/           每镜头配音 mp3
timeline.json        最终时间轴（合并了配音时长调整后的结果）
keyframes/           每镜头关键帧截图，方便人工检查匹配对不对
```

## 说明

- 素材匹配用的是轻量视觉特征，不是 CLIP 语义匹配，算得快也不用下载模型，但相应地也理解不了"这个素材内容是不是在讲同一件事"，只能判断"看着像不像"
- 文案提取只做 ASR（语音识别），没做 OCR 硬字幕兜底；如果你常用的参考视频是纯字幕无人声的混剪，这块目前会被跳过
- 匹配阈值（`MATCH_SCORE_THRESHOLD`）和多样性窗口（`DIVERSITY_WINDOW`）是脚本里给的经验默认值，不同素材库效果不一样，跑几次按实际效果调
- 曾用合成测试视频验证过拆镜头、素材匹配、剪映草稿的视频/音频/字幕三轨结构，但真实人声配音链路、真实素材库的匹配效果还没有大规模验证过，欢迎跑起来之后提 issue
