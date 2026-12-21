# 동결 배터리 열폭주 실습 환경 점검 (실습 전에 한 번 실행)
# 실행: powershell -ExecutionPolicy Bypass -File .\설치확인.ps1
$ok = 0; $bad = 0
function Show-Result($name, $pass, $detail) {
  if ($pass) { Write-Host ("[통과] " + $name + "  " + $detail) -ForegroundColor Green; $script:ok++ }
  else { Write-Host ("[확인 필요] " + $name + "  " + $detail) -ForegroundColor Yellow; $script:bad++ }
}
Set-Location $PSScriptRoot
$env:PYTHONUTF8 = "1"; $env:PYTHONIOENCODING = "utf-8"

# GPU (2부 3-D 해석에 필요. 1부는 GPU 없이 됩니다)
try {
  $gpu = (& nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader) 2>$null
  Show-Result "NVIDIA GPU" ($LASTEXITCODE -eq 0 -and $gpu) $gpu
} catch { Show-Result "NVIDIA GPU" $false "nvidia-smi 를 찾지 못했습니다. 2부(3-D)는 NVIDIA 그래픽 카드가 있어야 합니다." }

# Python 과 패키지
try {
  $pv = (& python -c "import sys;print('%d.%d' % sys.version_info[:2])") 2>$null
  $parts = $pv.Split('.')
  Show-Result "Python 3.10 이상" (([int]$parts[0] -eq 3) -and ([int]$parts[1] -ge 10)) $pv
  & python -c "import numpy, matplotlib, PIL, mcp" 2>$null
  Show-Result "numpy, matplotlib, pillow, mcp" ($LASTEXITCODE -eq 0) "없으면: pip install numpy matplotlib pillow mcp"
} catch { Show-Result "Python 3.10 이상" $false "python 을 찾지 못했습니다." }

# Claude Code
try {
  $cv = (& claude --version) 2>$null
  Show-Result "Claude Code" ($LASTEXITCODE -eq 0) $cv
} catch { Show-Result "Claude Code" $false "claude 를 찾지 못했습니다. README 의 설치 방법을 보세요." }

# 1부 계산 시험 (0-D, 수 초)
& python ..\check.py stack > $null 2>&1
Show-Result "1부 계산 시험 (0-D)" ($LASTEXITCODE -eq 0) "..\check.py stack"

# 2부 해석 프로그램 시험 (Iterations CFD: 저장소의 rust\target\release 또는 OFGPU_BIN_DIR)
& python ..\check.py solver > $null 2>&1
Show-Result "2부 해석 프로그램 시험 (3-D 솔버)" ($LASTEXITCODE -eq 0) "..\check.py solver (실패하면 직접 실행해 메시지를 보세요)"

Write-Host ""
Write-Host ("통과 " + $ok + "개, 확인 필요 " + $bad + "개")
Write-Host "Claude Code 는 처음 실행할 때 로그인해야 합니다. 수업 전에 한 번 실행해 두세요."
