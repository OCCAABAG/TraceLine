param([string]$Path,[string]$Out)
$ErrorActionPreference='Stop'
$app=New-Object -ComObject 'KWPS.Application'
try {
    $app.Visible=$false
    $app.DisplayAlerts=0
    $doc=$app.Documents.Open((Resolve-Path -LiteralPath $Path).Path,$false,$true)
    try {
        $doc.ExportAsFixedFormat([IO.Path]::GetFullPath($Out),17)
        Write-Output $doc.ComputeStatistics(2)
    } finally { $doc.Close(0) }
} finally { if ($app.Documents.Count -eq 0) { $app.Quit() } }
