# Run the BibGallery service hidden at logon (Startup folder shortcut). Usage:
#   powershell -ExecutionPolicy Bypass -File server\install_autostart_win.ps1 [-Uninstall]
param([switch]$Uninstall, [string]$Python = "C:\ProgramData\Anaconda3\envs\bibgallery\pythonw.exe")
$root = Split-Path -Parent $PSScriptRoot
$lnk = Join-Path ([Environment]::GetFolderPath("Startup")) "BibGallery.lnk"
if ($Uninstall) { Remove-Item $lnk -ErrorAction SilentlyContinue; "removed"; exit }
$sh = New-Object -ComObject WScript.Shell
$s = $sh.CreateShortcut($lnk)
$s.TargetPath = $Python
$s.Arguments = "`"$root\server\run.py`""
$s.WorkingDirectory = $root
$s.WindowStyle = 7
$s.Save()
Start-Process -FilePath $Python -ArgumentList "`"$root\server\run.py`"" -WorkingDirectory $root -WindowStyle Hidden
"installed: $lnk (service started)"
