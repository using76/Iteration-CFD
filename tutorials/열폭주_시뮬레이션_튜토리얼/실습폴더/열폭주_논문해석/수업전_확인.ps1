# 배터리 열폭주 전파 해석 실습 — 수업 전 점검 (한 번 실행)
# 실행: 이 폴더에서 powershell -ExecutionPolicy Bypass -File .\수업전_확인.ps1
$ok = 0; $bad = 0
function Show-Result($name, $pass, $detail) {
  if ($pass) { Write-Host ("[통과] " + $name + "  " + $detail) -ForegroundColor Green; $script:ok++ }
  else { Write-Host ("[확인 필요] " + $name + "  " + $detail) -ForegroundColor Yellow; $script:bad++ }
}
Set-Location $PSScriptRoot
$env:PYTHONUTF8 = "1"; $env:PYTHONIOENCODING = "utf-8"

# NVIDIA 그래픽 카드와 드라이버 (CUDA Version 13.0 이상)
try {
  $gpu = (& nvidia-smi --query-gpu=name,driver_version --format=csv,noheader) 2>$null
  $head = (& nvidia-smi) 2>$null | Select-String "CUDA (UMD )?Version:\s*([0-9]+)\.([0-9]+)"
  $cuda = if ($head) { [int]$head.Matches[0].Groups[2].Value } else { 0 }
  Show-Result "NVIDIA 그래픽 카드 · 드라이버" ($gpu -and $cuda -ge 13) ("$gpu  (CUDA Version " + $(if ($head) { $head.Matches[0].Groups[2].Value + "." + $head.Matches[0].Groups[3].Value } else { "?" }) + ", 13.0 이상이어야 합니다)")
} catch { Show-Result "NVIDIA 그래픽 카드 · 드라이버" $false "nvidia-smi 를 찾지 못했습니다. NVIDIA 그래픽 카드가 있으면 드라이버를 설치하세요. 없으면 3-D 를 CPU 로 풉니다: pip install scipy (시작하기.md 의 그래픽 카드가 없으면?)" }

# Visual C++ 런타임 (해석 프로그램이 씁니다)
$vc = Test-Path "$env:WINDIR\System32\vcruntime140.dll"
Show-Result "Visual C++ 런타임" $vc "없으면 Microsoft Visual C++ 재배포 패키지(x64, vc_redist.x64.exe)를 설치합니다"

# Python 과 패키지
try {
  $pv = (& python -c "import sys;print('%d.%d' % sys.version_info[:2])") 2>$null
  $parts = $pv.Split('.')
  Show-Result "Python 3.10 이상" (([int]$parts[0] -eq 3) -and ([int]$parts[1] -ge 10)) $pv
  & python -c "import numpy, matplotlib, PIL, mcp" 2>$null
  Show-Result "numpy, matplotlib, pillow, mcp" ($LASTEXITCODE -eq 0) "없으면: pip install numpy matplotlib pillow mcp"
} catch { Show-Result "Python 3.10 이상" $false "python 을 찾지 못했습니다." }

# git (저장소를 받을 때 씁니다)
try {
  $gv = (& git --version) 2>$null
  Show-Result "git" ($LASTEXITCODE -eq 0) $gv
} catch { Show-Result "git" $false "git 을 찾지 못했습니다. https://git-scm.com 에서 설치합니다." }

# Claude Code
try {
  $cv = (& claude --version) 2>$null
  Show-Result "Claude Code" ($LASTEXITCODE -eq 0) $cv
} catch { Show-Result "Claude Code" $false "claude 를 찾지 못했습니다. 시작하기.md 의 0 걸음을 보세요." }

# 논문 두 편
$papers = @(Get-ChildItem -Path ".\기존논문 및 자료" -Filter *.pdf -ErrorAction SilentlyContinue).Count
Show-Result "논문 두 편" ($papers -eq 2) ".\기존논문 및 자료 에 PDF $papers 개"

Write-Host ""
Write-Host ("통과 " + $ok + "개, 확인 필요 " + $bad + "개")
Write-Host "Claude Code 는 처음 실행할 때 로그인해야 합니다. 수업 전에 한 번 실행해 두세요."
