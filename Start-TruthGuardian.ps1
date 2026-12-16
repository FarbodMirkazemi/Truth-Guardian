param([ValidateSet('cpu','cuda','auto')][string]$Device='cuda',[switch]$Open,[switch]$CheckOnly)
$ErrorActionPreference='Stop'
$releasePython=if($env:TG_RELEASE_PYTHON){$env:TG_RELEASE_PYTHON}else{Join-Path $PSScriptRoot '.venv/Scripts/python.exe'}
if(-not (Test-Path -LiteralPath $releasePython -PathType Leaf)){throw 'Isolated release Python is unavailable. Run first-time installation or set TG_RELEASE_PYTHON.'}
$arguments=@('-I',(Join-Path $PSScriptRoot 'release_tools/launcher.py'),'--device',$Device)
if($Open){$arguments+='--open'}
if($CheckOnly){$arguments+='--check-only'}
& $releasePython @arguments
exit $LASTEXITCODE
