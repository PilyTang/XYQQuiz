# 0.5.11 开发交接

0.5.11 新增精简模式、自解压程序和双格式发布，保留 0.5.10 的启动修复及畅玩服布局。复现便携包请使用 `_internal/build-manifest.json` 记录的完整 Git 提交。公开测试可使用仓库内的模型配置、布局、题库和脱敏裁剪。完整私人游戏截图不在仓库中，相应回归会跳过。

独立透明浮层在 `src/xyq_quiz/desktop/game_overlay.py`，显示依据来自 `runtime/coordinator.py` 的 `GameHint`。验证方法及局限见 [精简模式与识别耗时](game-overlay-trial.md)。自解压程序位于 `packaging/self-extract/`，由 `scripts/build_sfx.py` 调用系统 .NET Framework 编译器封装已校验的 ZIP。

## 环境与启动

使用 Windows x64、Python 3.11；构建原生预览还需要 Visual Studio“使用 C++ 的桌面开发”工作负载及 Windows 10/11 SDK。脚本通过 vswhere 自动发现工具集。桌面运行依赖系统 WebView2 Evergreen Runtime。

```powershell
git clone https://github.com/PilyTang/XYQQuiz.git
Set-Location XYQQuiz
git switch main
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install --require-hashes -r requirements-release.txt
.venv\Scripts\python.exe -m pip install --no-build-isolation --no-deps -e .
.venv\Scripts\python.exe -m pip install "pytest==8.4.2" "pytest-asyncio==0.26.0"
Copy-Item config.example.json config.json
.venv\Scripts\xyq-quiz.exe --config config.json
```

仅首次建立配置时复制示例，保留已有配置中的用户设置。首次自动分档只在正常启动执行；自检和版本查询不消耗它。显卡检测仅用于分档，实际 OCR 和预览初始化仍各自验证、回退。

## 修改入口

| 范围 | 入口与说明 |
|---|---|
| 启动记录与状态目录 | `bootstrap.py`、`startup.py`、`runtime/paths.py`、`packaging/rth_startup.py`；[目录不可写修复](2026-10-13-desktop-startup.md) |
| 畅玩服会试 | `data/layouts/keju-changwan-exam.json`、`recognition/layout.py`、`launcher.build_services`；原有布局先匹配，新布局从内置资源加载，旧数据目录不必补写 |
| 畅玩服短选项 | `recognition/pipeline.py` 按布局选择 `OCRRole.OPTION_BODY`；仅用于已裁去字母和边框的选项区域，原有 `OPTION` 路径保留 |
| 首次硬件分档 | `src/xyq_quiz/performance/hardware_profile.py`、`config.py`；[分档与低配模式](low-resource-mode.md) |
| 后端保存与运行上限 | `performance/settings.py`、`performance/controller.py`；[显卡优先](2026-09-08-gpu-default.md) |
| 教师节识别 | `recognition/teachers_day.py`、`knowledge/teacher_matcher.py`、`runtime/coordinator.py`；[遮挡容错](teacher-cursor-occlusion.md) |
| 图标资源与更新 | [独立补充库与全来源边框匹配](teachers-day-supplement-icons.md)；官方更新不可覆盖补充记录 |
| 预览和框选 | [CPU/GPU 统一样式](overlay-style.md)；更改原生辅助程序后必须重新编译 |
| 发布 | `scripts/build-release.ps1`、`.github/workflows/release.yml`、`packaging/` |

以上源码简称均位于 `src/xyq_quiz/`。配置、日志、诊断和本地科举补题是用户数据，不进入发布包；不得将完整游戏截图加入 Git。

## 验证与发布

完整流程和授权条件见 [正式发布流程](release-process.md)。只有用户明确要求正式发布更新时才执行双平台发布；日常修复、测试、本地打包和本规则更新均不触发。

```powershell
.venv\Scripts\python.exe scripts/check_public_tree.py
git diff --check
.venv\Scripts\python.exe -m pytest -q
```

0.5.0 功能提交 `35f6f8e9d87b994a072edfc72016b94e4bc387a0` 的干净源码验证为 765 passed、3 skipped；本地冻结包 headless 自检为 9 PASS、1 WGC 跳过，并验证中文及空格解压路径。此数字对应功能提交，发布标签对应提交及最终结果以该标签的 GitHub Actions 为准。

合并到 main 后等待 CI 通过，再从对应干净提交创建版本标签。正式构建命令：

```powershell
.\scripts\build-release.ps1 -Version 0.5.11 -Commit (git rev-parse HEAD)
```

标签、应用版本、PE 版本、发布说明必须一致。后续正式标签工作流执行完整测试、公开树审计、冻结包构建与自检。GitHub Release 和 CNB 共用同一份 ZIP、自解压 EXE 和各自的校验文件。旧版客户端继续用 ZIP，新版优先用 EXE，详见 [CNB 更新与发布](cnb-updates.md)。若使用已验证的本地正式包同步，不再推送标签触发第二次构建。完整解压到新目录验证，保留 `longPathAware`，不要以源码运行代替冻结 EXE 验证。构建产物不提交 Git。

## 尚未解决的边界

- Windows 10 1909（18363.657）报告 `windows_capture.pyd / 0xC0000409`；原生捕获崩溃仍待定位，不能标为已修复。
- 硬件分档覆盖边界、保存、迁移、异常及本机读取；尚未在多台真实低端机器验证门槛和速度收益。
- 私人完整截图、全部系统/驱动/DPI 组合及长期活动现场验收不由公开测试替代。
- 畅玩服只完成反馈会试截图及变换回放，尚未完成多题面和活动现场连续答题验收；目录写入修复也不覆盖系统在 Python 启动前拦截的情况。

旧 `v0.4.1-handoff.md`、日期命名的实验文档和历史验收数字只用于追溯。当前行为以 README、[0.5.11 发布说明](releases/v0.5.11.md) 及上述专题文档为准。

0.5.9 增量说明：有效文字库为 3,166 条（官方 2,586 条、独立补充 580 条）；教师节有效官方 335 条、补充 114 条，共 449 条、366 个名称。来源审计见 [官网补充说明](2026-10-03-official-tools-bank.md)。判断题 574 条仅归档，未启用识别。

文字补充入口为 `knowledge/supplements.py`：`launcher.build_services` 在首次加载题库前初始化；支持旧平面格式与按 current.json 指向的不可变 generation。增量合并保留自有记录，完整校验后原子切换指针，失败保留旧库。官方 updater 加载补充并去重，构建清单同时记录原库及有效库数量。

识别诊断由 coordinator 保存最近完整识别场景，导出帧、运行状态、裁剪、布局和元数据一致；无一致场景时不拼接过期结果。诊断只写本地文件。

0.5.9 发布前修复后完整回归为 838 passed、3 skipped，覆盖升级、失败保留、重复启动、自定义目录、官方刷新与诊断一致性。该数量仅作历史记录。0.5.11 完整回归和冻结包结果以本版 Actions、发布记录和构建清单为准，源码回归不替代活动现场验收。
