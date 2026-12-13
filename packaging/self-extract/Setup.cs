using System;
using System.ComponentModel;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Windows.Forms;

namespace XYQQuiz.Setup
{
    public sealed class SetupWindow : Form
    {
        readonly string settings;
        readonly string previous;
        readonly string preferred;
        readonly TextBox folder = new TextBox();
        readonly Button browse = new Button();
        readonly Button reset = new Button();
        readonly Button action = new Button();
        readonly Button close = new Button();
        readonly CheckBox migrate = new CheckBox();
        readonly Label heading = new Label();
        readonly Label hint = new Label();
        readonly Label status = new Label();
        readonly ProgressBar bar = new ProgressBar();
        readonly Color ink = Color.FromArgb(29, 44, 68);
        readonly Color accent = Color.FromArgb(24, 87, 185);
        readonly Color warning = Color.FromArgb(163, 72, 10);
        readonly ToolTip tips = new ToolTip();
        bool busy, done;
        string installed;
        string displayedVersion;

        public SetupWindow(string settings, string previous, string preferred)
        {
            this.settings = settings;
            this.previous = previous;
            this.preferred = preferred;
            Text = "XYQQuiz  ·  自解压安装";
            StartPosition = FormStartPosition.CenterScreen;
            FormBorderStyle = FormBorderStyle.FixedDialog;
            MaximizeBox = false;
            AutoScaleDimensions = new SizeF(96, 96);
            AutoScaleMode = AutoScaleMode.Dpi;
            Font = new Font("Microsoft YaHei UI", 9.5f);
            BackColor = Color.White;
            ForeColor = ink;
            ClientSize = new Size(622, 380);
            Put(new Label { Text = "XYQQuiz    /    v" + PackageInfo.Version, ForeColor = accent,
                            Font = new Font(Font, FontStyle.Bold) }, 30, 23, 460, 26);
            heading.Font = new Font(Font.FontFamily, 16, FontStyle.Bold);
            Put(heading, 28, 52, 555, 39);
            Put(hint, 30, 100, 562, 47);
            folder.BorderStyle = BorderStyle.FixedSingle;
            folder.Font = new Font(Font.FontFamily, 11);
            Put(folder, 32, 155, 460, 32);
            Style(browse, "浏览…", false);
            Put(browse, 502, 152, 88, 34);
            Style(reset, "使用默认目录", false);
            Put(reset, 32, 201, 125, 32);
            migrate.Text = "复制旧版的配置、题库和本地补题";
            Put(migrate, 174, 201, 420, 32);
            Put(status, 30, 249, 562, 52);
            bar.Visible = false;
            Put(bar, 32, 207, 558, 12);
            Put(new Panel { BackColor = Color.FromArgb(225, 230, 238) }, 0, 304, 622, 1);
            Style(close, "取消", false);
            Put(close, 337, 323, 97, 37);
            Style(action, "开始安装", true);
            Put(action, 446, 323, 144, 37);
            AcceptButton = action;
            CancelButton = close;

            folder.TextChanged += delegate { RefreshTarget(); };
            browse.Click += delegate
            {
                using (var picker = new FolderBrowserDialog())
                {
                    picker.Description = "选择原程序所在目录或新建一个空文件夹。";
                    if (Directory.Exists(folder.Text)) picker.SelectedPath = folder.Text;
                    if (picker.ShowDialog(this) != DialogResult.OK) return;
                    string path = picker.SelectedPath;
                    if (Directory.GetParent(path) == null) path = Path.Combine(path, "XYQQuiz");
                    folder.Text = path;
                }
            };
            reset.Click += delegate
            {
                folder.Text = previous != null && SamePath(folder.Text, preferred) ? previous : preferred;
            };
            action.Click += delegate { if (done) OpenFolder(); else BeginInstall(); };
            close.Click += delegate { Close(); };
            FormClosing += delegate(object sender, FormClosingEventArgs args) { if (busy) args.Cancel = true; };
            FormClosed += delegate { tips.Dispose(); };
            folder.Text = previous ?? preferred;
            tips.SetToolTip(migrate, "只复制 config.json、data、user-data，原目录保持不变。自定义外部位置不会复制。");
        }

        void Put(Control control, int x, int y, int width, int height)
        {
            control.SetBounds(x, y, width, height);
            Controls.Add(control);
        }

        void Style(Button button, string text, bool primary)
        {
            button.Text = text;
            button.FlatStyle = FlatStyle.Flat;
            button.FlatAppearance.BorderColor = primary ? accent : Color.FromArgb(202, 211, 224);
            button.BackColor = primary ? accent : Color.White;
            button.ForeColor = primary ? Color.White : ink;
            button.Cursor = Cursors.Hand;
        }

        static bool SamePath(string a, string b)
        {
            return String.Equals(a.TrimEnd('\\'), b.TrimEnd('\\'), StringComparison.OrdinalIgnoreCase);
        }

        void RefreshTarget()
        {
            string version = Portable.InstalledVersion(folder.Text);
            displayedVersion = version;
            bool upgrade = version != null;
            heading.Text = upgrade ? "更新已有的 XYQQuiz" : "选择安装位置";
            hint.Text = upgrade
                ? "已检测到 v" + version + "。将替换程序文件，保留配置、题库、补题和日志。\n请先退出旧程序。旧程序文件会备份到同级目录。"
                : "请选择空文件夹，或选择旧版 XYQQuiz.exe 所在目录进行更新。\n解压后约占 " + (PackageInfo.ExpandedBytes / 1048576 + 1) + " MB，无需另装解压软件。";
            bool atDefault = SamePath(folder.Text, preferred);
            bool canReturn = atDefault && previous != null && !SamePath(previous, preferred);
            reset.Text = canReturn ? "返回原目录" : (preferred == @"D:\XYQQuiz" ? "改用 D 盘" : "使用默认目录");
            reset.Enabled = !atDefault || canReturn;
            tips.SetToolTip(reset, canReturn ? previous : preferred);
            migrate.Visible = !upgrade && previous != null;
            migrate.Checked = false;
            action.Text = upgrade ? "覆盖更新" : "开始安装";
            status.ForeColor = ink;
            try
            {
                Portable.Inspect(folder.Text);
                status.Text = folder.Text.StartsWith(@"C:\", StringComparison.OrdinalIgnoreCase)
                    ? "如果在 C 盘无法启动，建议选择其他可写磁盘上的短路径。"
                    : (migrate.Visible ? "可从以下位置复制数据，原目录将保留。\n" + previous
                                       : "点击下方按钮后开始解压，请勿在安装过程中启动程序。");
            }
            catch (Exception ex) { status.ForeColor = warning; status.Text = ex.Message; }
            tips.SetToolTip(status, status.Text);
        }

        void SetBusy(bool value)
        {
            busy = value;
            folder.ReadOnly = value || done;
            browse.Enabled = !value && !done;
            close.Enabled = action.Enabled = !value;
            reset.Visible = !value && !done;
            migrate.Visible = false;
            bar.Visible = value;
        }

        void BeginInstall()
        {
            string target, version;
            try
            {
                target = Portable.Normalized(folder.Text);
                version = Portable.Inspect(target);
                if (version != displayedVersion)
                {
                    folder.Text = target;
                    RefreshTarget();
                    MessageBox.Show(this, "目标目录已变化，请重新确认安装位置。", Text);
                    return;
                }
            }
            catch (Exception ex) { MessageBox.Show(this, ex.Message, Text, MessageBoxButtons.OK, MessageBoxIcon.Warning); return; }
            string copyFrom = migrate.Visible && migrate.Checked ? previous : null;
            folder.Text = target;
            SetBusy(true);
            status.ForeColor = ink;
            var worker = new BackgroundWorker { WorkerReportsProgress = true };
            worker.DoWork += delegate(object sender, DoWorkEventArgs e)
            {
                e.Result = Portable.Install(target, version, settings, copyFrom, worker.ReportProgress);
            };
            worker.ProgressChanged += delegate(object sender, ProgressChangedEventArgs e)
            {
                bar.Value = e.ProgressPercentage;
                status.Text = e.UserState + "   " + bar.Value + "%";
            };
            worker.RunWorkerCompleted += delegate(object sender, RunWorkerCompletedEventArgs e)
            {
                worker.Dispose();
                done = e.Error == null;
                SetBusy(false);
                if (!done)
                {
                    RefreshTarget();
                    string text = e.Error is UnauthorizedAccessException
                        ? "目录不可写或文件正被占用。请退出旧程序，或选择其他可写目录。\n" + e.Error.Message
                        : e.Error.Message;
                    MessageBox.Show(this, text, "安装未完成", MessageBoxButtons.OK, MessageBoxIcon.Warning);
                    return;
                }
                installed = target;
                heading.Text = "XYQQuiz 已就绪";
                hint.Text = "打开下方目录，双击 XYQQuiz.exe 即可运行。";
                string backup = (string)e.Result;
                status.Text = backup == null ? (copyFrom == null ? "安装完成。" : "已复制旧版数据，原目录保持不变。")
                    : "原程序文件已备份，确认新版正常后可删除该备份。\n" + backup;
                tips.SetToolTip(status, status.Text);
                close.Text = "完成";
                action.Text = "打开程序目录";
            };
            worker.RunWorkerAsync();
        }

        void OpenFolder()
        {
            try { Process.Start(new ProcessStartInfo(installed) { UseShellExecute = true }); }
            catch (Exception ex) { MessageBox.Show(this, ex.Message, Text); }
        }

        [STAThread]
        public static void Main()
        {
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            string local = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
            string settings = Path.Combine(local, "XYQQuiz");
            bool hasD = Directory.Exists(@"D:\") && new DriveInfo("D").DriveType == DriveType.Fixed;
            string preferred = Portable.PreferredFolder(hasD, local);
            string previous = Portable.FindPrevious(settings, preferred, new[] {
                Path.GetDirectoryName(Application.ExecutablePath),
                Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory),
                Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "Downloads"),
                Path.Combine(local, "Programs"), @"C:\", hasD ? @"D:\" : null
            });
            Application.Run(new SetupWindow(settings, previous, preferred));
        }
    }
}
