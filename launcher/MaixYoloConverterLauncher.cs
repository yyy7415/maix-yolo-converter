using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.RegularExpressions;
using System.Windows.Forms;
using System.Security.Principal;
using System.Threading.Tasks;
using Microsoft.Win32;

namespace MaixYoloConverterLauncher
{
    internal static class Program
    {
        private const string PythonGuide = "https://www.python.org/downloads/windows/";
        private const string PythonRequirement = "64 位 Python 3.10+";
        private const int MinPythonMinor = 10;
        private sealed class PythonCandidate
        {
            public string Path = "";
            public string Source = "";
            public string Version = "";
            public int Bits;
            public bool BasicValid;
            public bool RuntimeReady;
            public string MissingModules = "";
            public string TorchVersion = "";
            public bool CudaAvailable;
            public string CudaDevices = "";
            public string Error = "";
        }

        private sealed class ProbeEvidence
        {
            public string Command = "";
            public int ReturnCode = -1;
            public int DurationMs;
            public string Stdout = "";
            public string Stderr = "";
            public bool TimedOut;
            public string Error = "";
        }

        [STAThread]
        private static int Main(string[] args)
        {
            Application.EnableVisualStyles();
            if (args.Any(x => String.Equals(x, "--deep-probe-helper", StringComparison.OrdinalIgnoreCase)))
                return RunDeepProbeHelper(args);
            if (args.Any(x => String.Equals(x, "--deep-probe", StringComparison.OrdinalIgnoreCase)))
                return RunElevatedDeepProbe(args);
            string exeDir = AppDomain.CurrentDomain.BaseDirectory.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
            string projectRoot = FindProjectRoot(exeDir);
            if (projectRoot == null)
            {
                MessageBox.Show("找不到发行包的 src/maix_yolo_converter 和 requirements-converter.lock。\n请保持发行目录结构完整。",
                    "MaixYoloConverter 启动失败", MessageBoxButtons.OK, MessageBoxIcon.Error);
                return 1;
            }

            bool diagnostic = args.Any(x => String.Equals(x, "--diagnose-python", StringComparison.OrdinalIgnoreCase));
            string dataRoot = ResolveDataRoot(projectRoot);
            if (!diagnostic && IsSystemDrive(dataRoot))
            {
                dataRoot = SelectNonSystemDataRoot(projectRoot);
                if (dataRoot == null) return 2;
            }

            Directory.CreateDirectory(Path.Combine(dataRoot, "config"));
            Directory.CreateDirectory(Path.Combine(dataRoot, "cache"));
            Directory.CreateDirectory(Path.Combine(dataRoot, "temp"));

            if (!diagnostic)
            {
                PythonCandidate fast = DiscoverFastPythonCandidate(dataRoot);
                if (fast != null) return LaunchBootstrap(projectRoot, dataRoot, fast);
            }

            var candidates = DiscoverPythonCandidates(projectRoot, dataRoot);
            if (diagnostic)
            {
                string output = DiagnosticOutputPath(args, projectRoot);
                WriteDiagnostics(output, projectRoot, dataRoot, candidates);
                return candidates.Any(x => x.BasicValid) ? 0 : 2;
            }

            // The launcher only selects a runnable interpreter. Complete
            // dependency and toolchain validation belongs to Python's
            // EnvironmentProbeService after bootstrap starts.
            PythonCandidate selected = candidates.FirstOrDefault(x => x.BasicValid);
            if (selected == null)
            {
                PythonCandidate basic = candidates.FirstOrDefault(x => x.BasicValid);
                selected = ResolveIncompleteOrMissingPython(basic);
                if (selected == null) return 2;
            }
            return LaunchBootstrap(projectRoot, dataRoot, selected);
        }

        private static string ResolveDataRoot(string projectRoot)
        {
            string dataRoot = Environment.GetEnvironmentVariable("MAIX_YOLO_DATA_ROOT");
            string pointer = Path.Combine(projectRoot, ".maix-yolo-data-root");
            if (String.IsNullOrWhiteSpace(dataRoot) && File.Exists(pointer))
            {
                try { dataRoot = File.ReadAllText(pointer).Trim(); } catch { }
            }
            if (String.IsNullOrWhiteSpace(dataRoot)) dataRoot = Path.Combine(projectRoot, "maix_yolo_data");
            return Path.GetFullPath(dataRoot);
        }

        private static string SelectNonSystemDataRoot(string projectRoot)
        {
            MessageBox.Show("应用数据和 Docker 工具链不能放在系统盘。\n请选择非系统盘目录；应用会在其中创建 maix_yolo_data。",
                "选择数据目录", MessageBoxButtons.OK, MessageBoxIcon.Information);
            using (var folder = new FolderBrowserDialog())
            {
                folder.Description = "选择非系统盘数据目录";
                if (folder.ShowDialog() != DialogResult.OK) return null;
                string dataRoot = Path.Combine(folder.SelectedPath, "maix_yolo_data");
                if (IsSystemDrive(dataRoot))
                {
                    MessageBox.Show("所选目录仍位于系统盘，已取消。", "数据目录不安全", MessageBoxButtons.OK, MessageBoxIcon.Warning);
                    return null;
                }
                try { File.WriteAllText(Path.Combine(projectRoot, ".maix-yolo-data-root"), dataRoot); } catch { }
                return dataRoot;
            }
        }

        private static PythonCandidate ResolveIncompleteOrMissingPython(PythonCandidate basic)
        {
            if (basic != null)
            {
                DialogResult answer = MessageBox.Show(
                    "检测到可启动的 " + PythonRequirement + "：\n" + basic.Path
                    + "\n\n完整依赖检查将在应用内执行。\n\n点击“是”继续；点击“否”选择其他 python.exe；点击“取消”退出。",
                    "确认 Python 环境", MessageBoxButtons.YesNoCancel, MessageBoxIcon.Information);
                if (answer == DialogResult.Yes) return basic;
                if (answer == DialogResult.Cancel) return null;
                return BrowsePython();
            }

            DialogResult missing = MessageBox.Show(
                "没有发现 " + PythonRequirement + "。\n\n点击“是”选择已有 python.exe；点击“否”打开 Python 官方教程。",
                "需要 Python 3.10+", MessageBoxButtons.YesNoCancel, MessageBoxIcon.Information);
            if (missing == DialogResult.No)
            {
                Process.Start(new ProcessStartInfo(PythonGuide) { UseShellExecute = true });
                return null;
            }
            return missing == DialogResult.Yes ? BrowsePython() : null;
        }

        private static PythonCandidate BrowsePython()
        {
            using (var picker = new OpenFileDialog())
            {
                picker.Title = "选择 " + PythonRequirement + " 的 python.exe";
                picker.Filter = "python.exe|python.exe|所有文件|*.*";
                if (picker.ShowDialog() != DialogResult.OK) return null;
                PythonCandidate candidate = InspectPython(picker.FileName, "用户手动选择");
                if (!candidate.BasicValid)
                {
                    MessageBox.Show("所选文件不是可用的 " + PythonRequirement + "。\n" + candidate.Error,
                        "Python 不兼容", MessageBoxButtons.OK, MessageBoxIcon.Warning);
                    return null;
                }
                if (!candidate.RuntimeReady)
                {
                    DialogResult answer = MessageBox.Show(
                        "该 Python 缺少运行模块：" + candidate.MissingModules
                        + "\n\n是否使用它创建项目独立环境？",
                        "环境依赖不完整", MessageBoxButtons.YesNo, MessageBoxIcon.Information);
                    return answer == DialogResult.Yes ? candidate : null;
                }
                return candidate;
            }
        }

        private static int LaunchBootstrap(string projectRoot, string dataRoot, PythonCandidate selected)
        {
            string srcDir = Path.Combine(projectRoot, "src");
            var psi = new ProcessStartInfo
            {
                FileName = selected.Path,
                Arguments = "-m maix_yolo_converter.bootstrap --project-root " + Quote(projectRoot)
                    + " --data-root " + Quote(dataRoot) + " --base-python " + Quote(selected.Path)
                    + " --source " + Quote(selected.Source),
                WorkingDirectory = projectRoot,
                UseShellExecute = false,
                CreateNoWindow = true,
            };
            string existingPythonPath = Environment.GetEnvironmentVariable("PYTHONPATH") ?? String.Empty;
            psi.EnvironmentVariables["PYTHONPATH"] = String.IsNullOrWhiteSpace(existingPythonPath)
                ? srcDir : srcDir + Path.PathSeparator + existingPythonPath;
            psi.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8";
            ConfigureStorageEnvironment(psi, projectRoot, dataRoot);
            try
            {
                Process.Start(psi);
                return 0;
            }
            catch (Exception ex)
            {
                MessageBox.Show("启动引导程序失败：\n" + ex.Message,
                    "MaixYoloConverter 启动失败", MessageBoxButtons.OK, MessageBoxIcon.Error);
                return 1;
            }
        }

        private static PythonCandidate DiscoverFastPythonCandidate(string dataRoot)
        {
            var raw = new List<KeyValuePair<string, string>>();
            AddCandidate(raw, ReadBootstrapPython(Path.Combine(dataRoot, "config", "bootstrap.json")), "saved bootstrap");
            foreach (string value in ReadSettingsPythons(Path.Combine(dataRoot, "config", "settings.yaml")))
                AddCandidate(raw, value, "saved runtime settings");
            AddCandidate(raw, Environment.GetEnvironmentVariable("MAIX_YOLO_PYTHON"), "MAIX_YOLO_PYTHON");
            AddCandidate(raw, Path.Combine(dataRoot, "envs", "converter", "Scripts", "python.exe"), "managed converter environment");

            var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            foreach (var item in raw)
            {
                string path;
                try { path = Path.GetFullPath(item.Key.Trim()); } catch { continue; }
                if (!seen.Add(path)) continue;
                PythonCandidate candidate = InspectPython(path, item.Value);
                if (candidate.BasicValid) return candidate;
            }
            return null;
        }

        private static List<PythonCandidate> DiscoverPythonCandidates(string projectRoot, string dataRoot)
        {
            var raw = new List<KeyValuePair<string, string>>();
            AddCandidate(raw, ReadBootstrapPython(Path.Combine(dataRoot, "config", "bootstrap.json")), "已保存 bootstrap");
            foreach (string value in ReadSettingsPythons(Path.Combine(dataRoot, "config", "settings.yaml")))
                AddCandidate(raw, value, "已保存运行配置");
            AddCandidate(raw, Environment.GetEnvironmentVariable("MAIX_YOLO_PYTHON"), "MAIX_YOLO_PYTHON");
            AddCandidate(raw, Path.Combine(dataRoot, "envs", "converter", "Scripts", "python.exe"), "项目转换环境");
            foreach (string value in ReadCondaEnvironmentRegistry()) AddCandidate(raw, value, "Conda environments.txt");
            foreach (string value in FindPathCondaPythons()) AddCandidate(raw, value, "PATH Conda");
            foreach (string value in ReadPyLauncherPythons()) AddCandidate(raw, value, "py -0p");
            AddCandidate(raw, ResolveCommand("py.exe", "-3 -c \"import sys;print(sys.executable)\""), "py -3");
            string pathPython = ResolveCommand("where.exe", "python.exe");
            if (!String.IsNullOrWhiteSpace(pathPython))
                foreach (string value in pathPython.Split(new[] { '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries)) AddCandidate(raw, value, "PATH");
            foreach (string value in ReadRegisteredPythons()) AddCandidate(raw, value, "Windows Python 注册表");

            var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            var results = new List<PythonCandidate>();
            foreach (var item in raw)
            {
                if (String.IsNullOrWhiteSpace(item.Key)) continue;
                string path;
                try { path = Path.GetFullPath(item.Key.Trim()); } catch { continue; }
                if (!seen.Add(path)) continue;
                results.Add(InspectPython(path, item.Value));
            }
            return results;
        }

        private static void AddCandidate(List<KeyValuePair<string, string>> values, string path, string source)
        {
            if (!String.IsNullOrWhiteSpace(path)) values.Add(new KeyValuePair<string, string>(path.Trim(), source));
        }

        private static IEnumerable<string> ReadCondaEnvironmentRegistry()
        {
            string profile = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
            string path = Path.Combine(profile, ".conda", "environments.txt");
            if (!File.Exists(path)) yield break;
            string[] lines;
            try { lines = File.ReadAllLines(path); } catch { yield break; }
            foreach (string raw in lines)
            {
                string root = raw.Trim();
                if (root.Length > 0) yield return Path.Combine(root, "python.exe");
            }
        }

        private static IEnumerable<string> FindPathCondaPythons()
        {
            string conda = ResolveCommand("where.exe", "conda.exe");
            if (String.IsNullOrWhiteSpace(conda)) yield break;
            string executable = conda.Split(new[] { '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries)[0];
            string output = ResolveCommand(executable, "env list");
            if (String.IsNullOrWhiteSpace(output)) yield break;
            foreach (string raw in output.Split(new[] { '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries))
            {
                string line = raw.Trim();
                if (line.StartsWith("#")) continue;
                Match match = Regex.Match(line, @"([A-Za-z]:\\[^*]+)$");
                if (match.Success) yield return Path.Combine(match.Groups[1].Value.Trim(), "python.exe");
            }
        }

        private static IEnumerable<string> ReadRegisteredPythons()
        {
            foreach (RegistryHive hive in new[] { RegistryHive.CurrentUser, RegistryHive.LocalMachine })
            foreach (RegistryView view in new[] { RegistryView.Registry64, RegistryView.Registry32 })
            {
                RegistryKey root = null;
                RegistryKey pythonCore = null;
                try
                {
                    root = RegistryKey.OpenBaseKey(hive, view);
                    pythonCore = root.OpenSubKey(@"Software\Python\PythonCore");
                    if (pythonCore == null) continue;
                    foreach (string versionName in pythonCore.GetSubKeyNames())
                    {
                        Version version;
                        if (!Version.TryParse(versionName, out version) || version.Major != 3 || version.Minor < MinPythonMinor)
                            continue;
                        using (RegistryKey install = pythonCore.OpenSubKey(versionName + @"\InstallPath"))
                        {
                            if (install == null) continue;
                            string executable = install.GetValue("ExecutablePath") as string;
                            if (!String.IsNullOrWhiteSpace(executable)) yield return executable;
                            string directory = install.GetValue(null) as string;
                            if (!String.IsNullOrWhiteSpace(directory)) yield return Path.Combine(directory, "python.exe");
                        }
                    }
                }
                finally
                {
                    if (pythonCore != null) pythonCore.Dispose();
                    if (root != null) root.Dispose();
                }
            }
        }

        private static IEnumerable<string> ReadPyLauncherPythons()
        {
            string output = ResolveCommand("py.exe", "-0p");
            if (String.IsNullOrWhiteSpace(output)) yield break;
            foreach (string raw in output.Split(new[] { '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries))
            {
                Match match = Regex.Match(raw.Trim(), @"((?:[A-Za-z]:\\|\\\\).*?python(?:w)?\.exe)\s*$", RegexOptions.IgnoreCase);
                if (match.Success) yield return match.Groups[1].Value;
            }
        }

        private static PythonCandidate InspectPython(string path, string source)
        {
            var result = new PythonCandidate { Path = path, Source = source };
            if (!File.Exists(path)) { result.Error = "文件不存在"; return result; }
            string code =
                "import struct,sys\n" +
                "print('\\x1f'.join((sys.executable,'.'.join(map(str,sys.version_info[:3])),str(struct.calcsize('P')*8),'','','0','')))";
            string encoded = Convert.ToBase64String(Encoding.UTF8.GetBytes(code));
            try
            {
                var psi = new ProcessStartInfo(path, "-c \"import base64;exec(base64.b64decode('" + encoded + "'))\"")
                { UseShellExecute = false, CreateNoWindow = true, RedirectStandardOutput = true, RedirectStandardError = true };
                using (Process process = Process.Start(psi))
                {
                    string stdout = process.StandardOutput.ReadToEnd();
                    string stderr = process.StandardError.ReadToEnd();
                    if (!process.WaitForExit(20000)) { try { process.Kill(); } catch { } result.Error = "验证超时"; return result; }
                    if (process.ExitCode != 0) { result.Error = String.IsNullOrWhiteSpace(stderr) ? stdout.Trim() : stderr.Trim(); return result; }
                    string[] values = stdout.Trim().Split(new[] { '\x1f' });
                    if (values.Length < 7) { result.Error = "验证输出格式错误"; return result; }
                    result.Path = values[0]; result.Version = values[1];
                    Int32.TryParse(values[2], out result.Bits);
                    result.MissingModules = values[3]; result.TorchVersion = values[4];
                    result.CudaAvailable = values[5] == "1"; result.CudaDevices = values[6];
                    Version version;
                    result.BasicValid = Version.TryParse(result.Version, out version)
                        && version.Major == 3 && version.Minor >= MinPythonMinor && result.Bits == 64;
                    if (!result.BasicValid)
                        result.Error = "仅支持 " + PythonRequirement;
                    result.RuntimeReady = result.BasicValid;
                    return result;
                }
            }
            catch (Exception ex) { result.Error = ex.Message; return result; }
        }

        private static string ReadBootstrapPython(string path)
        {
            if (!File.Exists(path)) return null;
            try
            {
                Match match = Regex.Match(File.ReadAllText(path), "\\\"conversion_python\\\"\\s*:\\s*\\\"([^\\\"]+)\\\"");
                return match.Success ? Regex.Unescape(match.Groups[1].Value) : null;
            }
            catch { return null; }
        }

        private static IEnumerable<string> ReadSettingsPythons(string path)
        {
            if (!File.Exists(path)) yield break;
            string text;
            try { text = File.ReadAllText(path); } catch { yield break; }
            foreach (string key in new[] { "conversion_python_executable", "python_executable" })
            {
                Match match = Regex.Match(text, "(?m)^" + key + ":\\s*['\\\"]?([^'\\\"\\r\\n]+)");
                if (match.Success && !String.IsNullOrWhiteSpace(match.Groups[1].Value)) yield return match.Groups[1].Value.Trim();
            }
        }

        private static string ResolveCommand(string executable, string arguments)
        {
            try
            {
                var psi = new ProcessStartInfo(executable, arguments)
                { UseShellExecute = false, CreateNoWindow = true, RedirectStandardOutput = true, RedirectStandardError = true };
                using (Process process = Process.Start(psi))
                {
                    string output = process.StandardOutput.ReadToEnd();
                    process.WaitForExit(10000);
                    return process.HasExited && process.ExitCode == 0 ? output.Trim() : null;
                }
            }
            catch { return null; }
        }

        private static int RunElevatedDeepProbe(string[] args)
        {
            string request = ArgValue(args, "--request");
            string output = ArgValue(args, "--output");
            if (String.IsNullOrWhiteSpace(request) || String.IsNullOrWhiteSpace(output)) return 2;
            var psi = new ProcessStartInfo
            {
                FileName = Process.GetCurrentProcess().MainModule.FileName,
                Arguments = "--deep-probe-helper --request " + Quote(request) + " --output " + Quote(output),
                UseShellExecute = true,
                Verb = "runas",
                WindowStyle = ProcessWindowStyle.Hidden,
            };
            try
            {
                using (Process child = Process.Start(psi))
                {
                    if (!child.WaitForExit(65000))
                    {
                        try { child.Kill(); } catch { }
                        return 1460;
                    }
                    return child.ExitCode;
                }
            }
            catch (Win32Exception ex)
            {
                return ex.NativeErrorCode == 1223 ? 1223 : 5;
            }
            catch { return 1; }
        }

        private static int RunDeepProbeHelper(string[] args)
        {
            string requestPath = ArgValue(args, "--request");
            string outputPath = ArgValue(args, "--output");
            if (String.IsNullOrWhiteSpace(requestPath) || String.IsNullOrWhiteSpace(outputPath) || !File.Exists(requestPath)) return 2;
            try
            {
                string request = File.ReadAllText(Path.GetFullPath(requestPath), Encoding.UTF8);
                string requestId = JsonField(request, "request_id");
                string nonce = JsonField(request, "nonce");
                string dataRoot = Path.GetFullPath(JsonField(request, "data_root"));
                string requestedOutput = Path.GetFullPath(JsonField(request, "output_path"));
                string fullOutput = Path.GetFullPath(outputPath);
                if (String.IsNullOrWhiteSpace(requestId) || String.IsNullOrWhiteSpace(nonce)) return 3;
                if (!String.Equals(requestedOutput, fullOutput, StringComparison.OrdinalIgnoreCase)) return 3;
                if (IsSystemDrive(dataRoot) || !IsInside(Path.GetFullPath(requestPath), dataRoot) || !IsInside(fullOutput, dataRoot)) return 3;
                if (HasReparsePoint(Path.GetFullPath(requestPath), dataRoot) || HasReparsePoint(fullOutput, dataRoot)) return 3;

                string startedAt = DateTime.UtcNow.ToString("o");
                var evidence = new List<ProbeEvidence>();
                evidence.Add(RunProbe("docker_version", "docker.exe", "version --format \"{{json .}}\"", 12000));
                evidence.Add(RunProbe("docker_info", "docker.exe", "info --format \"{{json .}}\"", 12000));
                evidence.Add(RunProbe("docker_context", "docker.exe", "context show", 8000));
                ProbeEvidence containers = RunProbe("docker_ps", "docker.exe", "ps -a --format \"{{.ID}}|{{.Names}}|{{.Image}}|{{.Status}}\"", 12000);
                evidence.Add(containers);
                evidence.Add(RunProbe("docker_images", "docker.exe", "images --format \"{{.ID}}|{{.Repository}}:{{.Tag}}|{{.Size}}\"", 12000));
                evidence.Add(RunProbe("docker_system_df", "docker.exe", "system df --format \"{{json .}}\"", 12000));
                evidence.Add(RunProbe("docker_service", "sc.exe", "query com.docker.service", 8000));
                evidence.Add(RunProbe("wsl_status", "wsl.exe", "--status", 10000));
                evidence.Add(RunProbe("wsl_list", "wsl.exe", "-l -v", 10000));
                evidence.Add(RunProbe("windows_feature_wsl", "dism.exe", "/online /English /Get-FeatureInfo /FeatureName:Microsoft-Windows-Subsystem-Linux", 15000));
                evidence.Add(RunProbe("windows_feature_virtual_machine_platform", "dism.exe", "/online /English /Get-FeatureInfo /FeatureName:VirtualMachinePlatform", 15000));
                evidence.Add(RunProbe("windows_feature_hyper_v", "dism.exe", "/online /English /Get-FeatureInfo /FeatureName:Microsoft-Hyper-V-All", 15000));
                evidence.Add(RunProbe(
                    "system_virtualization", "powershell.exe",
                    "-NoProfile -NonInteractive -Command \"Get-CimInstance Win32_ComputerSystem | Select-Object HypervisorPresent,Model,Manufacturer | ConvertTo-Json -Compress\"",
                    12000));
                evidence.Add(RunProbe(
                    "nvidia_smi", "nvidia-smi.exe",
                    "--query-gpu=name,driver_version,memory.total --format=csv,noheader",
                    12000));

                if (containers.ReturnCode == 0)
                {
                    int count = 0;
                    foreach (string line in containers.Stdout.Split(new[] { '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries))
                    {
                        string id = line.Split('|')[0].Trim();
                        if (!Regex.IsMatch(id, "^[a-fA-F0-9]{12,64}$") || count++ >= 64) continue;
                        evidence.Add(RunProbe(
                            "docker_inspect_" + id.Substring(0, Math.Min(12, id.Length)), "docker.exe",
                            "inspect " + id + " --format \"{{.Id}}|{{.Name}}|{{.Config.Image}}|{{json .Mounts}}|{{json .State}}|{{json .HostConfig.DeviceRequests}}\"",
                            10000));
                    }
                }

                bool elevated = new WindowsPrincipal(WindowsIdentity.GetCurrent()).IsInRole(WindowsBuiltInRole.Administrator);
                var json = new StringBuilder();
                json.Append("{\n  \"request_id\": \"").Append(Json(requestId)).Append("\",");
                json.Append("\n  \"nonce\": \"").Append(Json(nonce)).Append("\",");
                json.Append("\n  \"protocol_version\": 1,");
                json.Append("\n  \"status\": \"available\",");
                json.Append("\n  \"started_at\": \"").Append(startedAt).Append("\",");
                json.Append("\n  \"completed_at\": \"").Append(DateTime.UtcNow.ToString("o")).Append("\",");
                json.Append("\n  \"elevated\": ").Append(elevated ? "true" : "false").Append(',');
                json.Append("\n  \"uac_result\": \"").Append(elevated ? "accepted" : "not_elevated").Append("\",");
                json.Append("\n  \"helper_version\": \"0.2.2\",");
                json.Append("\n  \"permissions\": {\"data_root_exists\": ").Append(Directory.Exists(dataRoot) ? "true" : "false").Append("},");
                json.Append("\n  \"evidence\": [\n");
                for (int index = 0; index < evidence.Count; index++)
                {
                    ProbeEvidence item = evidence[index];
                    json.Append("    {\"command\":\"").Append(Json(item.Command))
                        .Append("\",\"return_code\":").Append(item.ReturnCode)
                        .Append(",\"duration_ms\":").Append(item.DurationMs)
                        .Append(",\"stdout\":\"").Append(Json(item.Stdout))
                        .Append("\",\"stderr\":\"").Append(Json(item.Stderr))
                        .Append("\",\"timed_out\":").Append(item.TimedOut ? "true" : "false")
                        .Append(",\"error\":\"").Append(Json(item.Error)).Append("\"}");
                    json.Append(index + 1 == evidence.Count ? "\n" : ",\n");
                }
                json.Append("  ],\n  \"issues\": []\n}\n");
                Directory.CreateDirectory(Path.GetDirectoryName(fullOutput));
                string temporary = fullOutput + ".tmp";
                File.WriteAllText(temporary, json.ToString(), new UTF8Encoding(false));
                if (File.Exists(fullOutput)) File.Replace(temporary, fullOutput, null);
                else File.Move(temporary, fullOutput);
                return 0;
            }
            catch { return 1; }
        }

        private static ProbeEvidence RunProbe(string name, string executable, string arguments, int timeoutMs)
        {
            var result = new ProbeEvidence { Command = name };
            var timer = Stopwatch.StartNew();
            try
            {
                var psi = new ProcessStartInfo(executable, arguments)
                {
                    UseShellExecute = false,
                    CreateNoWindow = true,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true,
                };
                using (Process process = Process.Start(psi))
                {
                    Task<string> stdout = process.StandardOutput.ReadToEndAsync();
                    Task<string> stderr = process.StandardError.ReadToEndAsync();
                    if (!process.WaitForExit(timeoutMs))
                    {
                        result.TimedOut = true;
                        try { process.Kill(); } catch { }
                    }
                    else result.ReturnCode = process.ExitCode;
                    Task.WaitAll(new Task[] { stdout, stderr }, 2000);
                    result.Stdout = RedactAndLimit(stdout.IsCompleted ? stdout.Result : "");
                    result.Stderr = RedactAndLimit(stderr.IsCompleted ? stderr.Result : "");
                }
            }
            catch (Exception ex) { result.Error = RedactAndLimit(ex.Message); }
            timer.Stop();
            result.DurationMs = (int)Math.Min(Int32.MaxValue, timer.ElapsedMilliseconds);
            return result;
        }

        private static string RedactAndLimit(string value)
        {
            string text = value ?? "";
            string profile = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
            if (!String.IsNullOrWhiteSpace(profile)) text = text.Replace(profile, "%USERPROFILE%");
            text = Regex.Replace(text, "(?i)(token|password|secret|authorization)([\\s:=]+)([^\\s,;]+)", "$1$2[REDACTED]");
            return text.Length <= 65536 ? text : text.Substring(0, 65536) + "...[truncated]";
        }

        private static string ArgValue(string[] args, string name)
        {
            for (int index = 0; index < args.Length - 1; index++)
                if (String.Equals(args[index], name, StringComparison.OrdinalIgnoreCase)) return args[index + 1];
            return "";
        }

        private static string JsonField(string json, string name)
        {
            Match match = Regex.Match(json, "\\\"" + Regex.Escape(name) + "\\\"\\s*:\\s*\\\"((?:\\\\.|[^\\\"])*)\\\"");
            return match.Success ? Regex.Unescape(match.Groups[1].Value) : "";
        }

        private static bool IsInside(string path, string root)
        {
            string fullPath = Path.GetFullPath(path).TrimEnd('\\') + "\\";
            string fullRoot = Path.GetFullPath(root).TrimEnd('\\') + "\\";
            return fullPath.StartsWith(fullRoot, StringComparison.OrdinalIgnoreCase);
        }

        private static bool HasReparsePoint(string path, string root)
        {
            string fullRoot = Path.GetFullPath(root).TrimEnd('\\');
            string current = Path.GetDirectoryName(Path.GetFullPath(path));
            while (!String.IsNullOrWhiteSpace(current) && IsInside(current, fullRoot))
            {
                if (Directory.Exists(current) && (File.GetAttributes(current) & FileAttributes.ReparsePoint) != 0)
                    return true;
                if (String.Equals(current.TrimEnd('\\'), fullRoot, StringComparison.OrdinalIgnoreCase)) break;
                current = Path.GetDirectoryName(current);
            }
            return false;
        }

        private static string DiagnosticOutputPath(string[] args, string projectRoot)
        {
            for (int index = 0; index < args.Length - 1; index++)
                if (String.Equals(args[index], "--diagnose-python", StringComparison.OrdinalIgnoreCase) && !args[index + 1].StartsWith("--"))
                    return Path.GetFullPath(args[index + 1]);
            return Path.Combine(projectRoot, "python-diagnostics.json");
        }

        private static void WriteDiagnostics(string path, string projectRoot, string dataRoot, List<PythonCandidate> candidates)
        {
            var text = new StringBuilder();
            text.Append("{\n  \"project_root\": \"").Append(Json(projectRoot)).Append("\",\n");
            text.Append("  \"data_root\": \"").Append(Json(dataRoot)).Append("\",\n  \"candidates\": [\n");
            for (int index = 0; index < candidates.Count; index++)
            {
                PythonCandidate item = candidates[index];
                text.Append("    {\"path\": \"").Append(Json(item.Path)).Append("\", \"source\": \"").Append(Json(item.Source))
                    .Append("\", \"version\": \"").Append(Json(item.Version)).Append("\", \"bits\": ").Append(item.Bits)
                    .Append(", \"basic_valid\": ").Append(item.BasicValid ? "true" : "false")
                    .Append(", \"runtime_ready\": ").Append(item.RuntimeReady ? "true" : "false")
                    .Append(", \"missing_modules\": \"").Append(Json(item.MissingModules)).Append("\", \"torch\": \"")
                    .Append(Json(item.TorchVersion)).Append("\", \"cuda_available\": ").Append(item.CudaAvailable ? "true" : "false")
                    .Append(", \"cuda_devices\": \"").Append(Json(item.CudaDevices)).Append("\", \"error\": \"").Append(Json(item.Error)).Append("\"}");
                text.Append(index + 1 == candidates.Count ? "\n" : ",\n");
            }
            PythonCandidate selected = candidates.FirstOrDefault(x => x.RuntimeReady);
            text.Append("  ],\n  \"selected\": ").Append(selected == null ? "null" : "\"" + Json(selected.Path) + "\"").Append("\n}\n");
            string full = Path.GetFullPath(path); Directory.CreateDirectory(Path.GetDirectoryName(full));
            string temporary = full + ".tmp"; File.WriteAllText(temporary, text.ToString(), new UTF8Encoding(false));
            if (File.Exists(full)) File.Delete(full); File.Move(temporary, full);
        }

        private static string Json(string value)
        {
            return (value ?? "").Replace("\\", "\\\\").Replace("\"", "\\\"").Replace("\r", "\\r").Replace("\n", "\\n");
        }

        private static string Quote(string value) { return "\"" + value.Replace("\"", "\\\"") + "\""; }

        private static bool IsSystemDrive(string path)
        {
            string system = (Environment.GetEnvironmentVariable("SystemDrive") ?? "C:").TrimEnd('\\').ToUpperInvariant();
            string drive = Path.GetPathRoot(Path.GetFullPath(path)).TrimEnd('\\').ToUpperInvariant();
            return drive == system;
        }

        private static void ConfigureStorageEnvironment(ProcessStartInfo psi, string projectRoot, string dataRoot)
        {
            string cache = Path.Combine(dataRoot, "cache");
            string temp = Path.Combine(dataRoot, "temp");
            var values = new Dictionary<string, string>
            {
                { "MAIX_YOLO_PROJECT_ROOT", projectRoot }, { "MAIX_YOLO_DATA_ROOT", dataRoot },
                { "TEMP", temp }, { "TMP", temp }, { "TMPDIR", temp },
                { "HF_HOME", Path.Combine(cache, "huggingface") },
                { "HF_HUB_CACHE", Path.Combine(cache, "huggingface", "hub") },
                { "HUGGINGFACE_HUB_CACHE", Path.Combine(cache, "huggingface", "hub") },
                { "TRANSFORMERS_CACHE", Path.Combine(cache, "huggingface", "transformers") },
                { "HF_DATASETS_CACHE", Path.Combine(cache, "huggingface", "datasets") },
                { "TORCH_HOME", Path.Combine(cache, "torch") }, { "YOLO_CONFIG_DIR", Path.Combine(cache, "ultralytics") },
                { "MPLCONFIGDIR", Path.Combine(cache, "matplotlib") }, { "PIP_CACHE_DIR", Path.Combine(cache, "pip") },
                { "XDG_CACHE_HOME", Path.Combine(cache, "xdg") }, { "CUDA_CACHE_PATH", Path.Combine(cache, "cuda") },
                { "NUMBA_CACHE_DIR", Path.Combine(cache, "numba") }, { "TRITON_CACHE_DIR", Path.Combine(cache, "triton") },
                { "TORCHINDUCTOR_CACHE_DIR", Path.Combine(cache, "torchinductor") },
            };
            foreach (var item in values) psi.EnvironmentVariables[item.Key] = item.Value;
        }

        private static string FindProjectRoot(string startDir)
        {
            var dir = new DirectoryInfo(startDir);
            while (dir != null)
            {
                if (Directory.Exists(Path.Combine(dir.FullName, "src", "maix_yolo_converter"))
                    && File.Exists(Path.Combine(dir.FullName, "requirements-converter.lock"))) return dir.FullName;
                dir = dir.Parent;
            }
            return null;
        }
    }
}
