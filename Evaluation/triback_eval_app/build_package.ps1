# Builds triback_eval_app.zip: the Session Lab plus the pieces it imports from the
# rest of the repo, laid out the same way so relative imports still resolve.
#
#   powershell -ExecutionPolicy Bypass -File Evaluation\triback_eval_app\build_package.ps1
#
# Never copies .env, key files, outputs/runs, or bot sessions.

$ErrorActionPreference = "Stop"

$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$eval = Split-Path -Parent $here
$repo = Split-Path -Parent $eval
$study = Join-Path $repo "prototypes\tri_back_study_app"
$staging = Join-Path $here "build\triback_eval_app"
$zip = Join-Path $here "triback_eval_app.zip"

function Copy-Into([string]$source, [string]$destDir) {
    if (-not (Test-Path $source)) { throw "Missing: $source" }
    New-Item -ItemType Directory -Force -Path $destDir | Out-Null
    Copy-Item -Path $source -Destination $destDir -Force
}

if (Test-Path (Join-Path $here "build")) { Remove-Item -Recurse -Force (Join-Path $here "build") }
New-Item -ItemType Directory -Force -Path $staging | Out-Null
$dest = Join-Path $staging "Evaluation"

$appFiles = @(
    "app.py", "bot_auth.py", "eval_config.py", "eval_env.py", "eval_metrics.py",
    "eval_render.py", "eval_runner.py", "gold_labels.py", "session_index.py",
    "requirements.txt", "start.bat", "start.command", ".env.example", "readme.txt"
)
foreach ($name in $appFiles) { Copy-Into (Join-Path $eval $name) $dest }
foreach ($dir in @("static", "templates")) {
    Copy-Item -Recurse -Force (Join-Path $eval $dir) (Join-Path $dest $dir)
}

$patient = Join-Path $eval "patient_agent"
if (-not (Test-Path (Join-Path $patient "lib\patient.py"))) { throw "patient_agent is not on this machine." }
Get-ChildItem (Join-Path $patient "lib") -Filter *.py | ForEach-Object {
    Copy-Into $_.FullName (Join-Path $dest "patient_agent\lib")
}
Copy-Into (Join-Path $patient "references\patient_prompt_draft.txt") (Join-Path $dest "patient_agent\references")

# The colleague package is the 12 reviewed MedQA cards. Local dummy smoke cards stay out.
$cardNames = @(
    "medqa_test_279.json",
    "medqa_train_1877.json",
    "medqa_train_2094.json",
    "medqa_train_2149.json",
    "medqa_train_2214.json",
    "medqa_train_5094.json",
    "medqa_train_6021.json",
    "medqa_train_6937.json",
    "medqa_train_7824.json",
    "medqa_validation_322.json",
    "medqa_validation_65.json",
    "medqa_validation_775.json"
)
$cards = foreach ($name in $cardNames) {
    $path = Join-Path $eval "cards\$name"
    if (-not (Test-Path $path)) { throw "Missing reviewed card: Evaluation\cards\$name" }
    Get-Item $path
}
if ($cards.Count -ne 12) { throw "Expected 12 reviewed cards, found $($cards.Count)." }
$cardsDest = Join-Path $dest "cards"
$cards | ForEach-Object { Copy-Into $_.FullName $cardsDest }
# Rewrite staged copies to a colleague snapshot conversion so the packaged 12 cards
# do not trip gold_labels.assert_validated_gold_current() when the validated CSV is absent.
$rewriteCardsScript = @'
import json
import sys
from pathlib import Path

cards_dir = Path(sys.argv[1])
paths = sorted(cards_dir.glob("*.json"))
if len(paths) != 12:
    raise SystemExit(f"expected 12 staged cards, found {len(paths)}")
for path in paths:
    card = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(card, dict):
        raise SystemExit(f"invalid card JSON: {path.name}")
    card["conversion"] = "osce_cards_colleague_snapshot"
    path.write_text(json.dumps(card, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
'@
$rewriteCardsPath = Join-Path $here "build\_rewrite_staged_cards.py"
[IO.File]::WriteAllText($rewriteCardsPath, $rewriteCardsScript, (New-Object Text.UTF8Encoding $false))
& python $rewriteCardsPath $cardsDest
if ($LASTEXITCODE -ne 0) { throw "Failed to stamp colleague snapshot conversion on staged cards." }

# Write explicit clean colleague defaults (never copy developer outputs/last_config.json verbatim).
# The bot URL comes from the colleague's .env.
$colleagueCfg = [ordered]@{
    backend                = "vertex"
    model                  = ""
    temperature            = 0.05
    send_temperature       = $false
    seed                   = $null
    thinking_level         = "MINIMAL"
    max_output_tokens      = 120
    reply_max_sentences    = 2
    reply_max_words        = 35
    turn_retries           = 2
    n_candidates           = 1
    max_turns              = 26
    stall_repeat_limit     = 3
    attempts               = 3
    selection              = "first_passing"
    bot_url                = ""
    disposition_mode       = "amie_kg"
    triage_profile_id      = "low_back"
    allow_persona_override = $false
    allow_stub             = $false
    judge                  = $true
    intro_message          = "Hi, I'm TRI-BACK. I'm designed to help rule out concerning patterns with your low back pain. This is not a medical diagnosis. If you think you have an emergency, seek urgent care right away. Please provide accurate and specific answers for best results. Let's start with your age in years and your sex assigned at birth."
}
New-Item -ItemType Directory -Force -Path (Join-Path $dest "outputs") | Out-Null
$json = ($colleagueCfg | ConvertTo-Json -Depth 5) + "`n"
[IO.File]::WriteAllText((Join-Path $dest "outputs\last_config.json"), $json, (New-Object Text.UTF8Encoding $false))

# Study-app modules the arm renderer imports. No Reflex, no database.
$studyFiles = @(
    "tri_back_study_app\__init__.py",
    "tri_back_study_app\config.py",
    "tri_back_study_app\adapters\base.py",
    "tri_back_study_app\adapters\http_client.py",
    "tri_back_study_app\adapters\presentation.py",
    "tri_back_study_app\graph\__init__.py",
    "tri_back_study_app\graph\cytoscape_builder.py",
    "tri_back_study_app\graph\reasoning_formatter.py",
    "tri_back_study_app\graph\schemas.py",
    "tri_back_study_app\graph\v6_lookup.py",
    "tri_back_study_app\models\__init__.py",
    "tri_back_study_app\models\chat_types.py",
    "assets\tri_back_cytoscape.js",
    "assets\tri_back_cytoscape.css",
    "assets\graph_inline.js"
)
$studyDest = Join-Path $staging "prototypes\tri_back_study_app"
foreach ($rel in $studyFiles) {
    Copy-Into (Join-Path $study $rel) (Split-Path -Parent (Join-Path $studyDest $rel))
}

Copy-Into (Join-Path $here "SOP_colleague.txt") $staging
Rename-Item (Join-Path $staging "SOP_colleague.txt") "READ ME FIRST.txt"
$launcher = "@echo off`r`ncall `"%~dp0Evaluation\start.bat`"`r`n"
[IO.File]::WriteAllText((Join-Path $staging "Start TRI-BACK Session Lab.bat"), $launcher, (New-Object Text.ASCIIEncoding))
$macLauncher = @'
#!/bin/bash
cd "$(dirname "$0")" || exit 1
exec "$PWD/Evaluation/start.command"
'@
[IO.File]::WriteAllText((Join-Path $staging "Start TRI-BACK Session Lab.command"), $macLauncher, (New-Object Text.UTF8Encoding $false))

$leaks = Get-ChildItem $staging -Recurse -Force -File | Where-Object {
    $_.Name -eq ".env" -or $_.Name -like "secrets*" -or $_.Name -like "*key*.json" -or $_.FullName -like "*\outputs\runs\*" -or $_.Extension -eq ".pyc"
}
if ($leaks) { throw "Refusing to zip private files: $($leaks.FullName -join ', ')" }

if (Test-Path $zip) { Remove-Item -Force $zip }
# Python writes the zip so Mac starters keep Unix line endings and the executable bit.
# .NET's zipper marks entries as Windows files, and Archive Utility on a Mac then ignores the mode.
$zipper = @'
import stat
import sys
import time
import zipfile
from pathlib import Path

staging = Path(sys.argv[1])
dest = Path(sys.argv[2])
root = staging.parent
files = [path for path in staging.rglob("*") if path.is_file()]
with zipfile.ZipFile(dest, "w") as archive:
    for path in files:
        rel = path.relative_to(root).as_posix()
        data = path.read_bytes()
        if path.name.endswith(".command"):
            data = data.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
            if not data.startswith(b"#!/bin/bash\n"):
                raise SystemExit(f"{rel} is missing the bash shebang")
            mode = 0o755
        else:
            mode = 0o644
        info = zipfile.ZipInfo(rel)
        info.create_system = 3
        info.compress_type = zipfile.ZIP_DEFLATED
        info.date_time = time.localtime(path.stat().st_mtime)[:6]
        info.external_attr = (stat.S_IFREG | mode) << 16
        info.flag_bits |= 0x800
        archive.writestr(info, data)

with zipfile.ZipFile(dest) as archive:
    commands = [info for info in archive.infolist() if info.filename.endswith(".command")]
    if len(commands) != 2:
        raise SystemExit(f"expected 2 .command files, found {len(commands)}")
    for info in commands:
        if info.create_system != 3:
            raise SystemExit(f"{info.filename} create_system={info.create_system}")
        mode = (info.external_attr >> 16) & 0o777
        if mode != 0o755:
            raise SystemExit(f"{info.filename} mode {oct(mode)}")
        if b"\r" in archive.read(info):
            raise SystemExit(f"{info.filename} still has CR characters")
    print(f"zip ok: {len(archive.infolist())} files, Mac starters are executable")
'@
$zipperPath = Join-Path $here "build\_zip_package.py"
[IO.File]::WriteAllText($zipperPath, $zipper, (New-Object Text.UTF8Encoding $false))
& python $zipperPath $staging $zip
if ($LASTEXITCODE -ne 0) { throw "Zip build failed." }

$count = (Get-ChildItem $staging -Recurse -File -Force).Count
Write-Host "Built $zip ($count files, $($cards.Count) cards)."
