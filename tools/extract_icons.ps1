# tools/extract_icons.ps1
# 从本机开始菜单快捷方式 + 正在运行的进程里，抽取真实 App 图标（32x32 PNG）。
# 只读：不修改任何系统状态，只往 -OutDir 里写 PNG 和一份 manifest.json。

param(
    [Parameter(Mandatory = $true)][string]$OutDir,
    [int]$Limit = 400
)

Add-Type -AssemblyName System.Drawing
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

function Sanitize([string]$s) {
    if ([string]::IsNullOrWhiteSpace($s)) { return "app" }
    $bad = [System.IO.Path]::GetInvalidFileNameChars()
    $out = $s
    foreach ($c in $bad) { $out = $out.Replace($c, '_') }
    $out = $out.Trim()
    if ($out.Length -gt 50) { $out = $out.Substring(0, 50) }
    return $out
}

$shell = New-Object -ComObject WScript.Shell
$searchPaths = @(
    "$env:APPDATA\Microsoft\Windows\Start Menu\Programs",
    "$env:ProgramData\Microsoft\Windows\Start Menu\Programs",
    "$env:APPDATA\Microsoft\Internet Explorer\Quick Launch\User Pinned\TaskBar"
)

$lnks = @()
foreach ($p in $searchPaths) {
    if (Test-Path $p) {
        $lnks += Get-ChildItem -Path $p -Filter *.lnk -Recurse -ErrorAction SilentlyContinue
    }
}

$targets = New-Object System.Collections.ArrayList

foreach ($lnk in $lnks) {
    try { $target = $shell.CreateShortcut($lnk.FullName).TargetPath } catch { continue }
    if ([string]::IsNullOrWhiteSpace($target)) { continue }
    if (-not (Test-Path $target)) { continue }
    $ext = [System.IO.Path]::GetExtension($target).ToLower()
    if ($ext -ne ".exe") { continue }
    [void]$targets.Add([pscustomobject]@{ Path = $target; Name = $lnk.BaseName })
}

foreach ($proc in (Get-Process -ErrorAction SilentlyContinue)) {
    try {
        $p = $proc.Path
        if ($p -and (Test-Path $p)) {
            [void]$targets.Add([pscustomobject]@{ Path = $p; Name = $proc.ProcessName })
        }
    } catch { }
}

$seen = @{}
$records = New-Object System.Collections.ArrayList
$idx = 0

foreach ($t in $targets) {
    if ($records.Count -ge $Limit) { break }
    $key = $t.Path.ToLower()
    if ($seen.ContainsKey($key)) { continue }
    $seen[$key] = 1

    try {
        $ico = [System.Drawing.Icon]::ExtractAssociatedIcon($t.Path)
        if ($null -eq $ico) { continue }
        $bmp = $ico.ToBitmap()
        if ($bmp.Width -lt 8) { $bmp.Dispose(); $ico.Dispose(); continue }

        $name = Sanitize $t.Name
        $file = "icon_{0:d4}_{1}.png" -f $idx, $name
        $full = Join-Path $OutDir $file
        $bmp.Save($full, [System.Drawing.Imaging.ImageFormat]::Png)
        $bmp.Dispose(); $ico.Dispose()

        [void]$records.Add([pscustomobject]@{
            file   = $file
            name   = $t.Name
            source = $t.Path
        })
        $idx++
    } catch { continue }
}

$manifest = Join-Path $OutDir "manifest.json"
$records | ConvertTo-Json -Depth 3 | Out-File -FilePath $manifest -Encoding utf8

Write-Output ("extracted {0} icons -> {1}" -f $records.Count, $OutDir)
