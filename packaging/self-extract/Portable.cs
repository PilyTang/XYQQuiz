using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;

namespace XYQQuiz.Setup
{
    public static class Portable
    {
        const string Client = "XYQQuiz.exe";
        const string Location = "install-location.txt";
        // The application is moved out first and published last.
        static readonly string[] ProgramParts = {
            Client, "_internal", "README.txt", "LICENSE.txt", "THIRD_PARTY_NOTICES.txt", "一键自检.cmd"
        };
        static readonly StringComparison IgnoreCase = StringComparison.OrdinalIgnoreCase;

        public static string Normalized(string value)
        {
            string path = value.Trim().Trim('"').Replace('/', '\\');
            if (!Regex.IsMatch(path, @"^[A-Za-z]:\\") || path.IndexOf(':', 2) >= 0)
                throw new IOException("请选择本机磁盘上的完整文件夹路径。");
            path = Path.GetFullPath(path).TrimEnd('\\');
            if (path.Length <= 3) throw new IOException("请在磁盘下选择一个文件夹，例如 D:\\XYQQuiz。");
            return path;
        }

        static void CheckFolder(string path)
        {
            for (var dir = new DirectoryInfo(path); dir != null; dir = dir.Parent)
            {
                if (File.Exists(dir.FullName)) throw new IOException("路径中存在同名文件，请选择其他目录。");
                if (dir.Exists && (dir.Attributes & FileAttributes.ReparsePoint) != 0)
                    throw new IOException("安装目录包含链接或联接，请使用普通文件夹。");
            }
        }

        public static string InstalledVersion(string directory)
        {
            try
            {
                string root = Normalized(directory);
                string exe = Path.Combine(root, Client);
                string manifest = Path.Combine(root, @"_internal\build-manifest.json");
                if (!File.Exists(exe) || !File.Exists(manifest) || Directory.Exists(Path.Combine(root, ".git"))
                    || File.Exists(Path.Combine(root, ".git"))) return null;
                var info = FileVersionInfo.GetVersionInfo(exe);
                if (info.ProductName != "XYQQuiz" || info.OriginalFilename != Client) return null;
                return info.ProductVersion != null &&
                    Regex.IsMatch(info.ProductVersion, @"^\d+\.\d+\.\d+(-[a-z]+\.\d+)?$")
                    ? info.ProductVersion : null;
            }
            catch (Exception) { return null; } // An unavailable old location is not an install target.
        }

        public static string PreferredFolder(bool hasD, string local)
        {
            return hasD ? @"D:\XYQQuiz" : Path.Combine(local, @"Programs\XYQQuiz");
        }

        public static string FindPrevious(string settings, string preferred, IEnumerable<string> roots)
        {
            string saved = Path.Combine(settings, Location);
            try
            {
                if (File.Exists(saved))
                {
                    string path = File.ReadAllText(saved).Trim();
                    if (InstalledVersion(path) != null) return Normalized(path);
                }
            }
            catch (IOException) { }
            catch (UnauthorizedAccessException) { }

            // ZIP editions did not register an install path. Only use logs from
            // normal portable startup, never --version or --self-test runs.
            try
            {
                string logs = Path.Combine(settings, "startup-logs");
                if (Directory.Exists(logs))
                {
                    foreach (string file in Directory.GetFiles(logs, "startup-*.log").OrderByDescending(p => p).Take(20))
                    {
                        string[] lines = File.ReadLines(file).Take(20).ToArray();
                        if (lines.Length == 0 || !lines.Any(s => s.Contains("phase=portable-state "))) continue;
                        Match match = Regex.Match(lines[0], @"bootstrap pid=\d+ executable=([a-zA-Z]:\\.+)\\XYQQuiz\.exe$");
                        string path = match.Groups[1].Value;
                        if (match.Success && InstalledVersion(path) != null) return Normalized(path);
                    }
                }
            }
            catch (IOException) { }
            catch (UnauthorizedAccessException) { }

            if (InstalledVersion(preferred) != null) return preferred;
            foreach (string root in roots.Where(s => !String.IsNullOrWhiteSpace(s)).Distinct(StringComparer.OrdinalIgnoreCase))
            {
                try
                {
                    if (!Directory.Exists(root)) continue;
                    if (InstalledVersion(root) != null) return root;
                    foreach (var dir in new DirectoryInfo(root).GetDirectories("XYQQuiz*").OrderByDescending(d => d.LastWriteTimeUtc))
                    {
                        if (InstalledVersion(dir.FullName) != null) return dir.FullName;
                    }
                }
                catch (IOException) { }
                catch (UnauthorizedAccessException) { }
            }
            return null;
        }

        public static string Inspect(string path)
        {
            string root = Normalized(path);
            CheckFolder(root);
            if (root.Length + 1 + PackageInfo.LongestPath >= 260)
                throw new IOException("目录太长，请选择更短的路径，例如 D:\\XYQQuiz。");
            if (!Directory.Exists(root) || !Directory.EnumerateFileSystemEntries(root).Any()) return null;
            string version = InstalledVersion(root);
            if (version == null) throw new IOException("此目录非空，未识别到 XYQQuiz。请选择空目录或原程序所在目录。");
            if (new Version(version.Split('-')[0]) > new Version(PackageInfo.Version.Split('-')[0]))
                throw new IOException("此目录中的 XYQQuiz 版本更高，请勿降级覆盖。");
            foreach (string part in ProgramParts)
            {
                string name = Path.Combine(root, part);
                if (Directory.Exists(name) || File.Exists(name))
                {
                    if ((File.GetAttributes(name) & FileAttributes.ReparsePoint) != 0 ||
                        Directory.Exists(name) != (part == "_internal"))
                        throw new IOException("原程序文件类型异常，请选择新目录。");
                }
            }
            return version;
        }

        static string Hash(Stream stream)
        {
            using (var sha = SHA256.Create())
                return BitConverter.ToString(sha.ComputeHash(stream)).Replace("-", "").ToLowerInvariant();
        }

        // Keep this in sync with runtime/paths.py. A protected folder can have
        // old, stale files beside the exe even after state has moved to AppData.
        public static string StateFolder(string settings, string path)
        {
            string key;
            using (var text = new MemoryStream(Encoding.UTF8.GetBytes(Normalized(path).ToLowerInvariant())))
                key = Hash(text).Substring(0, 20);
            string alternate = Path.Combine(settings, "portable-state", key);
            return File.Exists(Path.Combine(alternate, "config.json")) ? alternate : path;
        }

        static void CopyState(string from, string to)
        {
            if ((File.GetAttributes(from) & FileAttributes.ReparsePoint) != 0)
                throw new IOException("原数据包含链接，无法自动迁移。请取消勾选并手动迁移。");
            if (File.Exists(from)) { File.Copy(from, to); return; }
            Directory.CreateDirectory(to);
            foreach (string item in Directory.EnumerateFileSystemEntries(from))
                CopyState(item, Path.Combine(to, Path.GetFileName(item)));
        }

        static void Unpack(string stage, Action<int, string> progress)
        {
            progress(0, "正在校验安装包…");
            using (Stream stream = typeof(Portable).Assembly.GetManifestResourceStream("portable.zip"))
            {
                if (stream == null || Hash(stream) != PackageInfo.Digest)
                    throw new InvalidDataException("安装包校验失败，请重新下载。");
                stream.Position = 0;
                using (var zip = new ZipArchive(stream, ZipArchiveMode.Read))
                {
                    long written = 0;
                    int previous = -1;
                    foreach (ZipArchiveEntry item in zip.Entries)
                    {
                        string name = item.FullName.Replace('\\', '/');
                        if (!name.StartsWith(PackageInfo.Prefix, StringComparison.Ordinal))
                            throw new InvalidDataException("安装包目录结构无效。");
                        if (name.EndsWith("/")) continue;
                        string relative = name.Substring(PackageInfo.Prefix.Length);
                        string file = Path.GetFullPath(Path.Combine(stage, relative));
                        if (!file.StartsWith(stage + "\\", IgnoreCase) || relative.Contains(":") ||
                            !(relative.StartsWith("_internal/", StringComparison.Ordinal) || ProgramParts.Contains(relative)))
                            throw new InvalidDataException("安装包包含意外的文件路径。");
                        Directory.CreateDirectory(Path.GetDirectoryName(file));
                        using (var input = item.Open())
                        using (var output = new FileStream(file, FileMode.CreateNew, FileAccess.Write, FileShare.None))
                        {
                            input.CopyTo(output);
                            if (output.Length != item.Length) throw new IOException("文件未完整写入：" + relative);
                        }
                        written += item.Length;
                        int percent = 5 + (int)(written * 88 / PackageInfo.ExpandedBytes);
                        if (percent != previous) progress(percent, "正在解压程序和题库…");
                        previous = percent;
                    }
                    if (written != PackageInfo.ExpandedBytes || InstalledVersion(stage) != PackageInfo.Version)
                        throw new InvalidDataException("解压后的程序版本或大小不符。");
                }
            }
        }

        static void MovePart(string from, string to, string part)
        {
            string source = Path.Combine(from, part), target = Path.Combine(to, part);
            if (Directory.Exists(source)) Directory.Move(source, target);
            else File.Move(source, target);
        }

        static void EnsureClosed(string root)
        {
            try
            {
                using (File.Open(Path.Combine(root, Client), FileMode.Open, FileAccess.ReadWrite, FileShare.None)) { }
            }
            catch (IOException ex)
            {
                throw new IOException("原程序正在使用中，请完全退出 XYQQuiz 后重试。", ex);
            }
        }

        // Move only known program files. No user files are moved out of the
        // existing directory, and no recursive delete is performed on old files.
        static void Publish(string root, string stage, string backup)
        {
            var saved = new Stack<string>();
            var installed = new Stack<string>();
            if (backup != null)
            {
                EnsureClosed(root);
                Directory.CreateDirectory(backup);
            }
            try
            {
                if (backup != null)
                {
                    foreach (string part in ProgramParts)
                    {
                        if (part != "_internal" && !File.Exists(Path.Combine(root, part))) continue;
                        MovePart(root, backup, part);
                        saved.Push(part);
                    }
                }
                // Keep existing empty directory ACLs. Only staged entries can
                // be installed; the executable is always the last one moved.
                var parts = Directory.GetFileSystemEntries(stage).Select(Path.GetFileName)
                    .OrderBy(part => part == Client ? 1 : 0);
                foreach (string part in parts)
                {
                    MovePart(stage, root, part);
                    installed.Push(part);
                }
            }
            catch (Exception failure)
            {
                try
                {
                    foreach (string part in installed) MovePart(root, stage, part);
                    foreach (string part in saved) MovePart(backup, root, part);
                    if (backup != null) Directory.Delete(backup);
                }
                catch (Exception restore)
                {
                    throw new IOException("未能完全还原旧版。请保留备份：" + backup + "\n" + restore.Message, failure);
                }
                if (backup == null) throw;
                throw new IOException("更新未完成，旧版已还原。请退出程序并检查目录权限。\n" + failure.Message, failure);
            }
        }

        public static string Install(string path, string expectedVersion, string settings, string copyFrom,
                                     Action<int, string> progress)
        {
            string root = Normalized(path);
            using (var mutex = new Mutex(false, @"Local\XYQQuiz.PortableSetup"))
            {
                try
                {
                    if (!mutex.WaitOne(0)) throw new IOException("另一份安装程序正在解压，请稍后重试。");
                }
                catch (AbandonedMutexException) { }
                try
                {
                    if (Inspect(root) != expectedVersion) throw new IOException("目标目录已变化，请重新确认。");
                    if (expectedVersion != null) EnsureClosed(root);
                    if (new DriveInfo(Path.GetPathRoot(root)).AvailableFreeSpace < PackageInfo.ExpandedBytes)
                        throw new IOException("磁盘空间不足，请选择其他磁盘。");
                    string parent = Path.GetDirectoryName(root);
                    string suffix = Guid.NewGuid().ToString("N").Substring(0, 12);
                    string stage = Path.Combine(parent, ".xyq-new-" + suffix);
                    string backup = expectedVersion == null ? null : Path.Combine(parent, ".xyq-backup-" + suffix);
                    if (Directory.Exists(stage) || Directory.Exists(backup)) throw new IOException("临时目录冲突，请重试。");
                    Directory.CreateDirectory(stage);
                    try
                    {
                        Unpack(stage, progress);
                        if (copyFrom != null)
                        {
                            if (expectedVersion != null || InstalledVersion(copyFrom) == null ||
                                StateFolder(settings, root) != root) throw new IOException("目标已有数据或原程序不存在，无法自动复制。");
                            string source = StateFolder(settings, Normalized(copyFrom));
                            CheckFolder(source);
                            if (root.StartsWith(source.TrimEnd('\\') + "\\", IgnoreCase))
                                throw new IOException("新目录不能放在旧数据目录内。");
                            progress(94, "正在复制配置、题库和本地补题…");
                            foreach (string name in new[] { "config.json", "data", "user-data" })
                            {
                                string item = Path.Combine(source, name);
                                if (File.Exists(item) || Directory.Exists(item)) CopyState(item, Path.Combine(stage, name));
                            }
                        }
                        progress(97, "正在安装 XYQQuiz…");
                        if (Inspect(root) != expectedVersion) throw new IOException("目标目录已变化，已停止安装。");
                        if (!Directory.Exists(root) && expectedVersion == null) Directory.Move(stage, root);
                        else Publish(root, stage, backup);
                    }
                    finally
                    {
                        try { if (Directory.Exists(stage)) Directory.Delete(stage, true); }
                        catch (IOException) { }
                        catch (UnauthorizedAccessException) { }
                    }
                    try
                    {
                        Directory.CreateDirectory(settings);
                        File.WriteAllText(Path.Combine(settings, Location), root, Encoding.UTF8);
                    }
                    catch (IOException) { }
                    catch (UnauthorizedAccessException) { }
                    progress(100, "安装完成");
                    return backup;
                }
                finally { mutex.ReleaseMutex(); }
            }
        }
    }
}
