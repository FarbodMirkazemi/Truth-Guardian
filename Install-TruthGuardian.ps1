param([Parameter(Mandatory=$true)][string]$AssetSource,[string]$Python='python',[switch]$CopyAssets)
$ErrorActionPreference='Stop'
$arguments=@('-X','utf8',(Join-Path $PSScriptRoot 'release_tools/install.py'),'--assets',$AssetSource)
if($CopyAssets){$arguments+='--copy-assets'}
& $Python @arguments
exit $LASTEXITCODE
