# Windows 自解压程序

`*-Setup.exe` 内含完整的 Windows x64 便携 ZIP。运行时不联网，不需要预先安装解压软件。请将自解压程序放在目标目录外，先退出正在运行的 XYQQuiz。

## 选择安装位置

- **原地更新**。默认选中已识别的旧版目录，点击“覆盖更新”后替换 `XYQQuiz.exe`、`_internal`、自检脚本及随包说明文件。保留配置、题库、补题、日志和诊断。整个 `_internal` 一起更换，防止旧依赖残留。旧程序文件留在同级的 `.xyq-backup-*` 目录，确认新版正常后可手动删除。备份仅包含被替换的程序文件。
- **首次使用**。没有找到旧版时默认使用 `D:\XYQQuiz`。没有可用的本地固定 D 盘时使用 `%LOCALAPPDATA%\Programs\XYQQuiz`。可手动输入完整路径或点击“浏览”选择目录。请选择短路径，避免非空的无关目录、磁盘根目录或目录联接。
- **从 C 盘搬到其他盘**。选择新目录，可勾选复制原来的 `config.json`、`data` 和 `user-data`。如果旧版实际使用用户目录的 `portable-state`，优先复制该处的数据。原目录不删除。配置文件原样复制，绝对路径仍指向原位置，自定义相对位置、外部题库和布局请单独核对。若原有数据有问题，可先使用不复制数据的全新安装排查。
- **完成后**。点击“打开程序目录”，双击 `XYQQuiz.exe`。自解压程序按当前用户权限写入，游戏捕获的权限请求仍由主程序发起。

自解压程序先读取上次成功安装后记录的 `%LOCALAPPDATA%\XYQQuiz\install-location.txt`，再查找最近的正常启动日志、默认路径、安装包附近及常用位置。仅选择包含 XYQQuiz 客户端和构建清单的目录。旧 ZIP 没有统一的安装记录，未识别时可手动定位到旧版 `XYQQuiz.exe` 所在的文件夹。有多个副本时，请确认路径后再点更新。

解压前校验内嵌 ZIP 的 SHA-256。新文件先写入目标盘同级暂存目录，旧文件被占用时会提示退出程序。替换过程中发生可捕获的异常时尝试还原。断电或强制结束可能中断还原，遇到这种情况请保留备份和原目录中的数据。0.5.10 需要约 315 MiB 解压空间，另留足复制数据所需的空间。

## 从已有便携 ZIP 构建

在 Windows x64 上使用 Python 3.11 和系统 .NET Framework 的 `csc.exe`。将同名 `.zip.sha256` 文件放在 ZIP 旁。

```powershell
.venv\Scripts\python.exe scripts\build_sfx.py release\XYQQuiz-v0.5.11-win10-win11-x64.zip
.venv\Scripts\python.exe -m pytest -q tests\integration\test_self_extract.py
```

脚本校验原 ZIP、文件清单、版本与逐文件摘要，生成 `*-Setup.exe` 和 `*-Setup.exe.sha256`。`scripts/build-release.ps1` 在 ZIP 生成后也会执行此步骤。后续 GitHub、CNB 发布同时提供 EXE、ZIP 和各自的校验文件。旧客户端仍读取 ZIP，新客户端优先使用 EXE。详见 [CNB 更新与发布](cnb-updates.md)。
