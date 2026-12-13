// Test the actual compiled WinExe in an isolated directory, without adding
// unattended installation switches to the distributed GUI.
using System;
using System.Drawing;
using System.IO;
using System.Linq;
using System.Text;
using System.Windows.Forms;
using XYQQuiz.Setup;

class SfxProbe
{
    [STAThread]
    static int Main(string[] args)
    {
        Console.OutputEncoding = Encoding.UTF8;
        string command = args[0], settings = args[1], target = args[2];
        try
        {
            switch (command)
            {
                case "default":
                    Console.WriteLine(Portable.PreferredFolder(args[3] == "D", settings));
                    break;
                case "find":
                    Console.WriteLine(Portable.FindPrevious(settings, target, args.Skip(3)));
                    break;
                case "inspect":
                    Console.WriteLine(Portable.Inspect(target));
                    break;
                case "render":
                case "click":
                case "relocate":
                    Application.EnableVisualStyles();
                    using (var form = new SetupWindow(settings, args.Length > 4 ? args[4] : null, target))
                    {
                        form.ShowInTaskbar = false;
                        form.Opacity = 0;
                        var button = (Button)form.AcceptButton;
                        var timer = new Timer { Interval = 100 };
                        form.Shown += delegate
                        {
                            if (command == "relocate")
                            {
                                form.Controls.OfType<Button>().Single(b => b.Text == "改用 D 盘" || b.Text == "使用默认目录").PerformClick();
                                var copy = form.Controls.OfType<CheckBox>().Single();
                                if (!copy.Visible || form.Controls.OfType<TextBox>().Single().Text != target)
                                    throw new Exception("Relocation controls unavailable");
                                copy.Checked = true;
                            }
                            if (command != "render") button.PerformClick();
                            timer.Start();
                        };
                        timer.Tick += delegate
                        {
                            if (!button.Enabled) return;
                            timer.Stop();
                            using (var image = new Bitmap(form.ClientSize.Width, form.ClientSize.Height))
                            {
                                using (var graphics = Graphics.FromImage(image)) graphics.Clear(form.BackColor);
                                foreach (Control c in form.Controls)
                                    if (c.Visible) c.DrawToBitmap(image, c.Bounds);
                                image.Save(args[3], System.Drawing.Imaging.ImageFormat.Png);
                            }
                            form.Close();
                        };
                        Application.Run(form);
                        timer.Dispose();
                        if (command != "render" && button.Text != "打开程序目录")
                            throw new Exception("GUI did not finish");
                    }
                    break;
                case "install":
                    string version = Portable.Inspect(target);
                    Console.WriteLine(Portable.Install(target, version, settings,
                        args.Length > 3 ? args[3] : null, (percent, message) => {}));
                    break;
                default: throw new ArgumentException(command);
            }
            return 0;
        }
        catch (Exception error) { Console.WriteLine(error); return 1; }
    }
}
