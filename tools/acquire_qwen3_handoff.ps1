#Requires -Version 5.1
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [ValidateNotNullOrEmpty()]
    [string]$OutputDirectory
)

Set-StrictMode -Version 2.0
$ErrorActionPreference = 'Stop'

$script:RepositoryId = 'Qwen/Qwen3-0.6B'
$script:RequiredRevision = 'c1899de289a04d12100db370d81485cdf75e47ca'
$script:CanonicalEndpoint = 'https://huggingface.co'
$script:RequiredFiles = @(
    'config.json',
    'model.safetensors',
    'merges.txt',
    'tokenizer.json',
    'tokenizer_config.json',
    'vocab.json'
)
$script:ReferenceValues = @{
    'model.safetensors' = @{
        Size = [long]1503300328
        Sha256 = 'f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b'
        XetHash = '6f87d3bff66602a9611e541180dec950a6b6a9068ca274ee43ac8f83550f0223'
    }
    'tokenizer.json' = @{
        Size = [long]11422654
        Sha256 = 'aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4'
        XetHash = '6aec39639a0a2d1ca966356b8c2b8426a484f80ff80731f44fa8482040713bdf'
    }
}
$script:Utf8NoBom = New-Object -TypeName System.Text.UTF8Encoding -ArgumentList $false
$script:OutputRoot = $null
$script:ArtifactsDirectory = $null
$script:EvidenceDirectory = $null
$script:LogPath = $null
$script:StatusPath = $null
$script:CacheDirectory = $null
$script:ResolvedCommitSha = $null
$script:GitTreeSha = $null
$script:MetadataUri = $null
$script:MetadataRetrievedUtc = $null
$script:MetadataStatusCode = $null
$script:AcquisitionStartedUtc = $null
$script:DownloadCommand = $null
$script:RawMetadataSha256 = $null
$script:PythonVersion = $null
$script:HubVersion = $null
$script:HfCliVersion = $null
$script:HfCliVersionSource = $null
$script:HfPythonLinkMethod = $null
$script:FailureMessage = $null
$script:FileResults = @()

function Protect-LogText {
    param([string]$Text)
    if ($null -eq $Text) { return '' }
    $safe = [regex]::Replace($Text, '(?i)\bhf_[A-Za-z0-9]{20,}\b', '[REDACTED_TOKEN]')
    $safe = [regex]::Replace($safe, '(?i)(Bearer\s+)[A-Za-z0-9._~-]+', '$1[REDACTED]')
    $safe = [regex]::Replace($safe, '(?i)([?&](?:access_token|token)=)[^&\s]+', '$1[REDACTED]')
    $safe = [regex]::Replace($safe, '[\r\n]+', ' ')
    return $safe
}

function Write-Utf8NoBom {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)][string]$Text
    )
    [System.IO.File]::WriteAllText($Path, $Text, $script:Utf8NoBom)
}

function Write-JsonFile {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)]$Value
    )
    $json = ConvertTo-Json -InputObject $Value -Depth 100
    Write-Utf8NoBom -Path $Path -Text ($json + [Environment]::NewLine)
}

function Write-AcquisitionLog {
    param([Parameter(Mandatory = $true)][string]$Message)
    $timestamp = [DateTime]::UtcNow.ToString('yyyy-MM-ddTHH:mm:ss.fffZ')
    $line = '[' + $timestamp + '] ' + (Protect-LogText $Message)
    Write-Host $line
    if ($script:LogPath) {
        [System.IO.File]::AppendAllText(
            $script:LogPath,
            $line + [Environment]::NewLine,
            $script:Utf8NoBom
        )
    }
}

function Write-HandoffStatus {
    param(
        [Parameter(Mandatory = $true)]
        [ValidateSet('INCOMPLETE', 'FAILED_CLOSED', 'ACQUIRED_PENDING_INDEPENDENT_REVIEW')]
        [string]$Status,
        [string]$Message = ''
    )
    if ([string]::IsNullOrWhiteSpace($script:StatusPath)) { return }
    $lines = New-Object 'System.Collections.Generic.List[string]'
    [void]$lines.Add('Status: ' + $Status)
    [void]$lines.Add('Updated (UTC): ' + [DateTime]::UtcNow.ToString('o'))
    if (-not [string]::IsNullOrWhiteSpace($Message)) {
        [void]$lines.Add('Note: ' + (Protect-LogText $Message))
    }
    $temporaryPath = $script:StatusPath + '.tmp'
    Write-Utf8NoBom -Path $temporaryPath -Text (($lines -join [Environment]::NewLine) + [Environment]::NewLine)
    if (Test-Path -LiteralPath $script:StatusPath) {
        [System.IO.File]::Replace($temporaryPath, $script:StatusPath, $null)
    } else {
        [System.IO.File]::Move($temporaryPath, $script:StatusPath)
    }
}

function Assert-NoReparsePointAncestors {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)][string]$Description
    )
    $cursor = [System.IO.Path]::GetFullPath($Path)
    $rootPath = [System.IO.Path]::GetPathRoot($cursor)
    while (-not [string]::IsNullOrWhiteSpace($cursor)) {
        if (-not (Test-Path -LiteralPath $cursor -PathType Container)) {
            throw ('Cannot verify ' + $Description + ' path component: ' + $cursor)
        }
        $item = Get-Item -LiteralPath $cursor -Force -ErrorAction Stop
        if (($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
            throw ($Description + ' path contains a symbolic link, junction, or other reparse point: ' + $cursor)
        }
        if ($cursor.Equals($rootPath, [StringComparison]::OrdinalIgnoreCase)) { break }
        $parent = [System.IO.Path]::GetDirectoryName($cursor)
        if ([string]::IsNullOrWhiteSpace($parent) -or $parent.Equals($cursor, [StringComparison]::OrdinalIgnoreCase)) { break }
        $cursor = $parent
    }
}

function Get-VerifiedHfLauncherInfo {
    param(
        [Parameter(Mandatory = $true)][string]$HfExecutable,
        [Parameter(Mandatory = $true)][string]$PythonExecutable
    )
    if ([System.IO.Path]::GetExtension($HfExecutable) -ine '.exe' -or
        [System.IO.Path]::GetExtension($PythonExecutable) -ine '.exe') {
        throw 'The hf and python commands must resolve to Windows .exe launchers so their installation link can be checked.'
    }
    $hfDirectory = [System.IO.Path]::GetDirectoryName([System.IO.Path]::GetFullPath($HfExecutable))
    $launcherScript = $null
    foreach ($candidateName in @('hf-script.py', 'hf-script.pyw')) {
        $candidatePath = Join-Path $hfDirectory $candidateName
        if (Test-Path -LiteralPath $candidatePath -PathType Leaf) {
            $launcherScript = $candidatePath
            break
        }
    }
    if (-not $launcherScript) {
        throw 'Cannot prove that hf and python use the same installation: expected the standard hf-script.py(w) console launcher beside hf.exe.'
    }

    $launcherText = [System.IO.File]::ReadAllText($launcherScript)
    $newlineIndex = $launcherText.IndexOf("`n")
    $shebang = if ($newlineIndex -ge 0) { $launcherText.Substring(0, $newlineIndex) } else { $launcherText }
    $shebang = [regex]::Replace($shebang, '\r$', '')
    if ($shebang -notmatch '^#!\s*(?<Interpreter>.+?)\s*$') {
        throw 'Cannot prove the hf launcher interpreter: its companion script has no absolute Python shebang.'
    }
    $launcherPython = $Matches['Interpreter'].Trim()
    if (-not [System.IO.Path]::IsPathRooted($launcherPython) -or
        -not (Test-Path -LiteralPath $launcherPython -PathType Leaf)) {
        throw 'Cannot prove the hf launcher interpreter: the shebang target is not an existing absolute file.'
    }
    if ($launcherText -notmatch '(?im)^\s*from\s+huggingface_hub\.cli\.hf\s+import\s+main\b') {
        throw 'Cannot prove the hf CLI package identity: the launcher does not use huggingface_hub.cli.hf:main.'
    }

    $resolvedLauncherPython = (Resolve-Path -LiteralPath $launcherPython -ErrorAction Stop).Path
    $resolvedSelectedPython = (Resolve-Path -LiteralPath $PythonExecutable -ErrorAction Stop).Path
    if (-not $resolvedLauncherPython.Equals($resolvedSelectedPython, [StringComparison]::OrdinalIgnoreCase)) {
        throw 'The hf launcher and selected python.exe resolve to different interpreters. Refusing to imply their package versions are linked.'
    }
    return [pscustomobject]@{
        LauncherScript = $launcherScript
        InterpreterPath = $resolvedLauncherPython
        LinkMethod = 'hf-script.py(w) shebang matches python.exe; companion entry point imports huggingface_hub.cli.hf:main'
    }
}

function Get-Field {
    param($Object, [Parameter(Mandatory = $true)][string]$Name)
    if ($null -eq $Object) { return $null }
    $property = $Object.PSObject.Properties[$Name]
    if ($null -ne $property) { return $property.Value }
    return $null
}

function Get-UpstreamSha256 {
    param($Entry)
    $candidate = Get-Field $Entry 'sha256'
    if ($candidate -is [string] -and $candidate -match '^(?i)[0-9a-f]{64}$') {
        return $candidate.ToLowerInvariant()
    }
    $lfs = Get-Field $Entry 'lfs'
    $candidate = Get-Field $lfs 'sha256'
    if ($candidate -is [string] -and $candidate -match '^(?i)[0-9a-f]{64}$') {
        return $candidate.ToLowerInvariant()
    }
    $oid = Get-Field $lfs 'oid'
    if ($oid -is [string] -and $oid -match '^(?i)(?:sha256:)?([0-9a-f]{64})$') {
        return $Matches[1].ToLowerInvariant()
    }
    return $null
}

function Get-UpstreamXetHash {
    param($Entry)
    $candidate = Get-Field $Entry 'xetHash'
    if ($null -eq $candidate) { $candidate = Get-Field $Entry 'xet_hash' }
    if ($null -eq $candidate) {
        $xet = Get-Field $Entry 'xet'
        $candidate = Get-Field $xet 'hash'
        if ($null -eq $candidate) { $candidate = Get-Field $xet 'xetHash' }
    }
    if ($candidate -is [string] -and $candidate -match '^(?i)[0-9a-f]{64}$') {
        return $candidate.ToLowerInvariant()
    }
    return $null
}

function Get-UpstreamBlobId {
    param($Entry)
    $candidate = Get-Field $Entry 'blobId'
    if ($null -eq $candidate) { $candidate = Get-Field $Entry 'blob_id' }
    if ($null -eq $candidate) { $candidate = Get-Field $Entry 'oid' }
    if ($candidate -is [string] -and $candidate -match '^(?i)[0-9a-f]{40}$') {
        return $candidate.ToLowerInvariant()
    }
    return $null
}

function Get-UpstreamSize {
    param($Entry)
    $candidate = Get-Field $Entry 'size'
    if ($null -eq $candidate) {
        $candidate = Get-Field (Get-Field $Entry 'lfs') 'size'
    }
    if ($null -eq $candidate) { return $null }
    try { return [long]$candidate } catch { return $null }
}

function Test-HasStoragePointerMetadata {
    param($Entry)
    # Treat even an empty LFS object as pointer metadata; partial metadata must not
    # be mistaken for an ordinary Git file.
    if ($null -ne (Get-Field $Entry 'lfs')) { return $true }
    return ($null -ne (Get-UpstreamXetHash $Entry))
}

function Write-ProvenanceReport {
    param([Parameter(Mandatory = $true)][string]$Status)
    if (-not $script:EvidenceDirectory) { return }
    $reportPath = Join-Path $script:EvidenceDirectory 'provenance-report.md'
    $treeText = if ($script:GitTreeSha) { '`' + $script:GitTreeSha + '`' } else { 'Unavailable in the captured Hub metadata response; no tree SHA is claimed.' }
    $lines = New-Object 'System.Collections.Generic.List[string]'
    [void]$lines.Add('# JARVIS Qwen3 artifact handoff report')
    [void]$lines.Add('')
    [void]$lines.Add('Status: **' + $Status + '**')
    [void]$lines.Add('')
    [void]$lines.Add('A package is complete only when the root `handoff-status.txt` and this report both say `ACQUIRED_PENDING_INDEPENDENT_REVIEW`. Missing, `INCOMPLETE`, `FAILED_CLOSED`, or temporary status files mean the package must not be treated as complete.')
    [void]$lines.Add('')
    [void]$lines.Add('- Repository: `' + $script:RepositoryId + '`')
    [void]$lines.Add('- Required revision: `' + $script:RequiredRevision + '`')
    [void]$lines.Add('- Resolved commit SHA: `' + [string]$script:ResolvedCommitSha + '`')
    [void]$lines.Add('- Git tree SHA: ' + $treeText)
    [void]$lines.Add('- Canonical endpoint: `' + $script:CanonicalEndpoint + '`')
    [void]$lines.Add('- Metadata response URI: `' + [string]$script:MetadataUri + '`')
    [void]$lines.Add('- Metadata HTTP status: `' + [string]$script:MetadataStatusCode + '`')
    [void]$lines.Add('- Raw metadata response SHA-256: `' + [string]$script:RawMetadataSha256 + '`')
    [void]$lines.Add('- Metadata retrieved (UTC): `' + [string]$script:MetadataRetrievedUtc + '`')
    [void]$lines.Add('- Acquisition started (UTC): `' + [string]$script:AcquisitionStartedUtc + '`')
    [void]$lines.Add('- Python: `' + [string]$script:PythonVersion + '`; `huggingface_hub`: `' + [string]$script:HubVersion + '`; `hf` CLI: `' + [string]$script:HfCliVersion + '` (' + [string]$script:HfCliVersionSource + ')')
    [void]$lines.Add('- `hf`/Python installation link: **verified** — ' + [string]$script:HfPythonLinkMethod)
    [void]$lines.Add('- PowerShell: `' + $PSVersionTable.PSVersion.ToString() + '`')
    [void]$lines.Add('- Exact download operation: `' + (Protect-LogText ([string]$script:DownloadCommand)) + '`')
    [void]$lines.Add('')
    [void]$lines.Add('The acquisition helper does not change JARVIS trust flags, copy files into `models/qwen3/`, or run inference. A successful local metadata match is pending independent review and is not reported as accepted provenance or official-weight inference.')
    [void]$lines.Add('')
    [void]$lines.Add('## File checks')
    [void]$lines.Add('')
    [void]$lines.Add('| Path | Upstream size | Actual size | Upstream Git blob SHA-1 | LFS content SHA-256 | Xet identifier | Actual SHA-256 | Content identity check |')
    [void]$lines.Add('|---|---:|---|---|---|---|---|---|')
    foreach ($result in $script:FileResults) {
        [void]$lines.Add('| `' + $result.Path + '` | ' + [string]$result.UpstreamSize + ' | ' + [string]$result.ActualSize + ' | `' + [string]$result.UpstreamBlobId + '` | `' + [string]$result.UpstreamSha256 + '` | `' + [string]$result.XetHash + '` | `' + [string]$result.ActualSha256 + '` | ' + [string]$result.ContentIdentityCheck + ' |')
    }
    [void]$lines.Add('')
    [void]$lines.Add('## Evidence limitations')
    [void]$lines.Add('')
    [void]$lines.Add('- Git commit SHA, Git tree SHA, Git blob SHA-1, LFS content SHA-256, Xet identifiers, and locally measured SHA-256 are recorded as distinct fields.')
    [void]$lines.Add('- An Xet identifier or Git blob ID for an LFS pointer is not treated as the downloaded file content SHA-256.')
    [void]$lines.Add('- Any missing upstream metadata, unavailable tree SHA, or failed comparison remains visible in the raw response and acquisition log; failures stop acquisition.')
    [void]$lines.Add('- The two JARVIS trust flags remain false pending independent acceptance of the evidence package.')
    if ($script:FailureMessage) {
        [void]$lines.Add('')
        [void]$lines.Add('Failure: ' + (Protect-LogText $script:FailureMessage))
    }
    Write-Utf8NoBom -Path $reportPath -Text (($lines -join [Environment]::NewLine) + [Environment]::NewLine)
}

function Get-RawHubMetadata {
    param([Parameter(Mandatory = $true)][string]$Uri)
    $request = [System.Net.HttpWebRequest]::Create($Uri)
    $request.Method = 'GET'
    $request.Accept = 'application/json'
    $request.UserAgent = 'JARVIS-H5.3.2-artifact-handoff/1.0'
    $request.Timeout = 60000
    $request.ReadWriteTimeout = 60000
    $request.AllowAutoRedirect = $false
    $request.AutomaticDecompression = [System.Net.DecompressionMethods]::GZip -bor [System.Net.DecompressionMethods]::Deflate
    $response = $request.GetResponse()
    try {
        if ($response.StatusCode -ne [System.Net.HttpStatusCode]::OK) {
            throw ('Hub metadata request returned HTTP ' + [string]$response.StatusCode)
        }
        $finalUri = $response.ResponseUri
        if ($finalUri.Scheme -ne 'https' -or $finalUri.Host -ine 'huggingface.co') {
            throw ('Metadata response resolved to an unexpected host: ' + $finalUri.Host)
        }
        $memory = New-Object System.IO.MemoryStream
        try {
            $responseStream = $response.GetResponseStream()
            try { $responseStream.CopyTo($memory) } finally { $responseStream.Dispose() }
            $bytes = $memory.ToArray()
        } finally {
            $memory.Dispose()
        }
        return [pscustomobject]@{
            Bytes = $bytes
            Text = [System.Text.Encoding]::UTF8.GetString($bytes)
            FinalUri = $finalUri.AbsoluteUri
            StatusCode = [int]$response.StatusCode
        }
    } finally {
        $response.Dispose()
    }
}

function Write-ReportFailure {
    param([Parameter(Mandatory = $true)][string]$Message)
    $script:FailureMessage = Protect-LogText $Message
    try { Write-HandoffStatus -Status 'FAILED_CLOSED' -Message $script:FailureMessage } catch { }
    try { Write-AcquisitionLog ('FAILURE: ' + $script:FailureMessage) } catch { }
    try { Write-ProvenanceReport -Status 'FAILED_CLOSED' } catch { }
}

try {
    # Check endpoint overrides before creating any output. Only the canonical Hub host is allowed.
    $configuredEndpoint = [Environment]::GetEnvironmentVariable('HF_ENDPOINT', [System.EnvironmentVariableTarget]::Process)
    if ($null -ne $configuredEndpoint -and $configuredEndpoint -cne $script:CanonicalEndpoint) {
        throw 'HF_ENDPOINT is set to a non-canonical value. No output was created.'
    }

    # The repo is public. Do not pass, print, or save credentials; disable implicit token use in every child tool.
    $env:HF_ENDPOINT = $script:CanonicalEndpoint
    $env:HF_HUB_DISABLE_IMPLICIT_TOKEN = '1'
    $env:HF_HUB_DISABLE_PROGRESS_BARS = '1'
    $env:HF_HUB_DISABLE_TELEMETRY = '1'
    $env:PYTHONDONTWRITEBYTECODE = '1'
    foreach ($tokenVariable in @('HF_TOKEN', 'HUGGINGFACE_HUB_TOKEN', 'HUGGING_FACE_HUB_TOKEN')) {
        [Environment]::SetEnvironmentVariable($tokenVariable, $null, [System.EnvironmentVariableTarget]::Process)
    }

    if ($PSVersionTable.PSVersion -lt [Version]'5.1') {
        throw 'PowerShell 5.1 or newer is required.'
    }

    $pythonCommand = Get-Command python -CommandType Application -ErrorAction Stop
    $hfCommand = Get-Command hf -CommandType Application -ErrorAction Stop
    $pythonExe = $pythonCommand.Source
    $hfExe = $hfCommand.Source
    if ([string]::IsNullOrWhiteSpace($pythonExe) -or [string]::IsNullOrWhiteSpace($hfExe)) {
        throw 'Could not resolve python.exe and hf.exe.'
    }

    $launcherInfo = Get-VerifiedHfLauncherInfo -HfExecutable $hfExe -PythonExecutable $pythonExe
    $script:HfPythonLinkMethod = $launcherInfo.LinkMethod
    $launcherDirectory = [System.IO.Path]::GetDirectoryName($launcherInfo.LauncherScript)
    $pythonIdentityCode = 'import json,sys; sys.path[0]=sys.argv[1]; import huggingface_hub; print(json.dumps(dict(python_version=sys.version.split()[0],python_executable=sys.executable,huggingface_hub_version=huggingface_hub.__version__,huggingface_hub_file=huggingface_hub.__file__)))'
    $identityOutput = & $pythonExe -c $pythonIdentityCode $launcherDirectory 2>&1
    $identityExitCode = $LASTEXITCODE
    if ($identityExitCode -ne 0) {
        throw 'Could not query the Python/huggingface_hub installation used by the hf launcher.'
    }
    $identityJson = (($identityOutput | Out-String).Trim())
    try {
        $hubIdentity = ConvertFrom-Json -InputObject $identityJson
    } catch {
        throw 'The Python/huggingface_hub identity query returned invalid JSON; no output was created.'
    }
    $script:PythonVersion = [string](Get-Field $hubIdentity 'python_version')
    $reportedPython = [string](Get-Field $hubIdentity 'python_executable')
    $script:HubVersion = [string](Get-Field $hubIdentity 'huggingface_hub_version')
    $hubModuleFile = [string](Get-Field $hubIdentity 'huggingface_hub_file')
    if ($script:PythonVersion -notmatch '^\d+\.\d+\.\d+(?:[A-Za-z0-9.+_-]+)?$' -or
        $script:HubVersion -notmatch '^\d+\.\d+\.\d+(?:(?:a|b|rc)\d+|\.post\d+|\.dev\d+)?(?:\+[0-9A-Za-z]+(?:[._-][0-9A-Za-z]+)*)?$') {
        throw 'Python or huggingface_hub returned an invalid version string; no output was created.'
    }
    if ([string]::IsNullOrWhiteSpace($reportedPython) -or
        [string]::IsNullOrWhiteSpace($hubModuleFile) -or
        -not (Test-Path -LiteralPath $reportedPython -PathType Leaf) -or
        -not (Test-Path -LiteralPath $hubModuleFile -PathType Leaf)) {
        throw 'The launcher Python or imported huggingface_hub module path could not be verified.'
    }
    $resolvedReportedPython = (Resolve-Path -LiteralPath $reportedPython -ErrorAction Stop).Path
    $resolvedSelectedPython = (Resolve-Path -LiteralPath $pythonExe -ErrorAction Stop).Path
    if (-not $resolvedReportedPython.Equals($resolvedSelectedPython, [StringComparison]::OrdinalIgnoreCase)) {
        throw 'The Python identity query resolved to a different interpreter than the verified hf launcher.'
    }
    $script:HfCliVersion = $script:HubVersion
    $script:HfCliVersionSource = 'huggingface_hub version imported by the verified hf launcher interpreter'

    $hfHelp = & $hfExe --help 2>&1
    $hfHelpExit = $LASTEXITCODE
    if ($hfHelpExit -ne 0 -or (($hfHelp | Out-String) -notmatch '(?im)^\s*download\b')) {
        throw 'The installed hf command does not expose the documented download subcommand.'
    }
    $hfDownloadHelp = & $hfExe download --help 2>&1
    $hfDownloadHelpExit = $LASTEXITCODE
    $hfDownloadHelpText = $hfDownloadHelp | Out-String
    if ($hfDownloadHelpExit -ne 0 -or $hfDownloadHelpText -notmatch '--revision' -or $hfDownloadHelpText -notmatch '--local-dir') {
        throw 'The installed hf download command lacks required --revision or --local-dir support.'
    }
} catch {
    [Console]::Error.WriteLine((Protect-LogText $_.Exception.Message))
    exit 1
}

try {
    if ($OutputDirectory -notmatch '^(?:[A-Za-z]:[\\/]|\\\\)') {
        throw 'OutputDirectory must be a fully qualified Windows drive or UNC path; relative paths are refused.'
    }
    $repositoryRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
    if (-not (Test-Path -LiteralPath (Join-Path $repositoryRoot '.git'))) {
        throw 'The helper must run from the checked-out JARVIS repository; no .git marker was found beside tools/.'
    }
    Assert-NoReparsePointAncestors -Path $repositoryRoot -Description 'Repository'
    $requestedOutput = [System.IO.Path]::GetFullPath($OutputDirectory)
    $parentPath = [System.IO.Path]::GetDirectoryName($requestedOutput)
    $leafName = [System.IO.Path]::GetFileName($requestedOutput)
    if ([string]::IsNullOrWhiteSpace($leafName) -or [string]::IsNullOrWhiteSpace($parentPath)) {
        throw 'OutputDirectory must name a new child directory.'
    }
    if (-not (Test-Path -LiteralPath $parentPath -PathType Container)) {
        throw 'The output parent must already exist; create it explicitly and choose a new child directory.'
    }
    $resolvedParent = (Resolve-Path -LiteralPath $parentPath).Path
    Assert-NoReparsePointAncestors -Path $resolvedParent -Description 'Output parent'
    $script:OutputRoot = Join-Path $resolvedParent $leafName
    $pathSeparator = [string][System.IO.Path]::DirectorySeparatorChar
    $alternatePathSeparator = [string][System.IO.Path]::AltDirectorySeparatorChar
    $repoWithSeparator = $repositoryRoot
    if (-not $repoWithSeparator.EndsWith($pathSeparator) -and -not $repoWithSeparator.EndsWith($alternatePathSeparator)) {
        $repoWithSeparator += $pathSeparator
    }
    if ($script:OutputRoot.Equals($repositoryRoot, [StringComparison]::OrdinalIgnoreCase) -or
        $script:OutputRoot.StartsWith($repoWithSeparator, [StringComparison]::OrdinalIgnoreCase)) {
        throw 'OutputDirectory must be outside the JARVIS Git repository.'
    }
    if (Test-Path -LiteralPath $script:OutputRoot) {
        throw 'OutputDirectory already exists. Choose a new destination; existing data will not be overwritten.'
    }

    $startedUtc = [DateTime]::UtcNow.ToString('o')
    $script:AcquisitionStartedUtc = $startedUtc
    New-Item -ItemType Directory -Path $script:OutputRoot -ErrorAction Stop | Out-Null
    $script:StatusPath = Join-Path $script:OutputRoot 'handoff-status.txt'
    Write-HandoffStatus -Status 'INCOMPLETE' -Message 'Acquisition started. Do not treat this directory as a complete handoff unless the status is updated after all checks.'
    $script:CacheDirectory = Join-Path $script:OutputRoot 'hf-cache'
    if (Test-Path -LiteralPath $script:CacheDirectory) { throw 'The isolated HF cache path unexpectedly exists.' }
    $env:HF_HOME = $script:CacheDirectory
    $env:HF_HUB_CACHE = Join-Path $script:CacheDirectory 'hub'
    $env:HUGGINGFACE_HUB_CACHE = $env:HF_HUB_CACHE
    $env:HF_XET_CACHE = Join-Path $script:CacheDirectory 'xet'
    $env:HF_ASSETS_CACHE = Join-Path $script:CacheDirectory 'assets'
    $env:HF_TOKEN_PATH = Join-Path $script:CacheDirectory 'token'
    $script:ArtifactsDirectory = Join-Path $script:OutputRoot 'artifacts'
    $script:EvidenceDirectory = Join-Path $script:OutputRoot 'evidence'
    New-Item -ItemType Directory -Path $script:ArtifactsDirectory -ErrorAction Stop | Out-Null
    New-Item -ItemType Directory -Path $script:EvidenceDirectory -ErrorAction Stop | Out-Null
    $script:LogPath = Join-Path $script:EvidenceDirectory 'acquisition-log.txt'
    [System.IO.File]::WriteAllText($script:LogPath, '', $script:Utf8NoBom)
    Write-AcquisitionLog 'Starting pinned artifact handoff. No token is passed or recorded.'
    Write-AcquisitionLog ('Python version: ' + $script:PythonVersion)
    Write-AcquisitionLog ('huggingface_hub version: ' + $script:HubVersion)
    Write-AcquisitionLog ('hf CLI version: ' + $script:HfCliVersion + ' (source: ' + $script:HfCliVersionSource + ')')
    Write-AcquisitionLog ('PowerShell version: ' + $PSVersionTable.PSVersion.ToString())
    Write-AcquisitionLog ('Canonical endpoint accepted: ' + $script:CanonicalEndpoint)

    [System.Net.ServicePointManager]::SecurityProtocol = [System.Net.SecurityProtocolType]::Tls12
    $script:MetadataUri = $script:CanonicalEndpoint + '/api/models/' + $script:RepositoryId + '/revision/' + $script:RequiredRevision + '?blobs=true'
    Write-AcquisitionLog ('Requesting raw pinned-revision metadata from ' + $script:MetadataUri)
    $rawMetadata = Get-RawHubMetadata -Uri $script:MetadataUri
    $script:MetadataRetrievedUtc = [DateTime]::UtcNow.ToString('o')
    $script:MetadataStatusCode = [int]$rawMetadata.StatusCode
    $repositoryInfoPath = Join-Path $script:EvidenceDirectory 'repository-info.json'
    [System.IO.File]::WriteAllBytes($repositoryInfoPath, $rawMetadata.Bytes)
    $rawHasher = [System.Security.Cryptography.SHA256]::Create()
    try {
        $script:RawMetadataSha256 = [BitConverter]::ToString($rawHasher.ComputeHash($rawMetadata.Bytes)).Replace('-', '').ToLowerInvariant()
    } finally {
        $rawHasher.Dispose()
    }
    $info = ConvertFrom-Json -InputObject $rawMetadata.Text

    if ((Get-Field $info 'id') -cne $script:RepositoryId) {
        throw 'Hub metadata repository identity did not exactly match Qwen/Qwen3-0.6B.'
    }
    $script:ResolvedCommitSha = [string](Get-Field $info 'sha')
    if ($script:ResolvedCommitSha -cne $script:RequiredRevision -or
        $script:ResolvedCommitSha -notmatch '^(?i)[0-9a-f]{40}$') {
        throw ('Resolved commit SHA did not exactly match the required revision: ' + $script:ResolvedCommitSha)
    }

    $treeValue = Get-Field $info 'tree_sha'
    if ($null -eq $treeValue) { $treeValue = Get-Field $info 'treeSha' }
    if ($null -eq $treeValue) { $treeValue = Get-Field $info 'tree' }
    if ($treeValue -is [string] -and $treeValue -match '^(?i)[0-9a-f]{40}$') {
        $script:GitTreeSha = $treeValue.ToLowerInvariant()
    } elseif ($null -ne $treeValue) {
        $nestedTreeSha = Get-Field $treeValue 'sha'
        if ($nestedTreeSha -is [string] -and $nestedTreeSha -match '^(?i)[0-9a-f]{40}$') {
            $script:GitTreeSha = $nestedTreeSha.ToLowerInvariant()
        }
    }

    $siblingsValue = Get-Field $info 'siblings'
    if ($null -eq $siblingsValue) { throw 'Hub metadata did not include a complete siblings file listing.' }
    $siblings = @($siblingsValue)
    if ($siblings.Count -eq 0) { throw 'Hub metadata returned an empty file listing.' }
    $entriesByName = @{}
    $treeFiles = New-Object 'System.Collections.Generic.List[object]'
    foreach ($entry in $siblings) {
        $name = [string](Get-Field $entry 'rfilename')
        if ([string]::IsNullOrWhiteSpace($name)) { throw 'A revision file entry had no canonical rfilename.' }
        if ($entriesByName.ContainsKey($name)) { throw ('Duplicate path in upstream listing: ' + $name) }
        $entriesByName[$name] = $entry
        $fileSize = Get-UpstreamSize $entry
        $blobId = Get-UpstreamBlobId $entry
        $upstreamSha = Get-UpstreamSha256 $entry
        $xetHash = Get-UpstreamXetHash $entry
        $lfsMetadata = Get-Field $entry 'lfs'
        [void]$treeFiles.Add([ordered]@{
            path = $name
            size_bytes = $fileSize
            git_blob_sha1 = $blobId
            lfs_metadata = $lfsMetadata
            xet_hash = $xetHash
            upstream_content_sha256 = $upstreamSha
            raw_entry = $entry
        })
    }
    foreach ($requiredName in $script:RequiredFiles) {
        if (-not $entriesByName.ContainsKey($requiredName)) {
            throw ('Required file is absent from the pinned revision: ' + $requiredName)
        }
        $entry = $entriesByName[$requiredName]
        $upstreamSize = Get-UpstreamSize $entry
        $upstreamSha = Get-UpstreamSha256 $entry
        $upstreamBlob = Get-UpstreamBlobId $entry
        $upstreamXet = Get-UpstreamXetHash $entry
        $hasPointerMetadata = Test-HasStoragePointerMetadata $entry
        if ($null -eq $upstreamSize -or $upstreamSize -le 0) {
            throw ('Missing canonical size metadata for ' + $requiredName)
        }
        if ($hasPointerMetadata -and $null -eq $upstreamSha) {
            throw ('LFS/Xet entry has no canonical content SHA-256 for ' + $requiredName + '; pointer identity alone is insufficient.')
        }
        if (-not $hasPointerMetadata -and $null -eq $upstreamBlob) {
            throw ('Ordinary Git entry has no canonical blob SHA-1 for ' + $requiredName)
        }
    }

    foreach ($referenceName in $script:ReferenceValues.Keys) {
        $reference = $script:ReferenceValues[$referenceName]
        $entry = $entriesByName[$referenceName]
        $observedSize = Get-UpstreamSize $entry
        $observedSha = Get-UpstreamSha256 $entry
        $observedXet = Get-UpstreamXetHash $entry
        if ($observedSize -ne $reference.Size) {
            throw ('Pinned upstream size mismatch for ' + $referenceName + ': expected ' + $reference.Size + ', got ' + $observedSize)
        }
        if ($observedSha -ine $reference.Sha256) {
            throw ('Pinned upstream SHA-256 metadata mismatch or unavailable for ' + $referenceName)
        }
        if ($observedXet -ine $reference.XetHash) {
            throw ('Pinned upstream Xet metadata mismatch or unavailable for ' + $referenceName)
        }
    }

    $treeDocument = [ordered]@{
        repository_id = $script:RepositoryId
        endpoint = $script:CanonicalEndpoint
        requested_revision = $script:RequiredRevision
        resolved_commit_sha = $script:ResolvedCommitSha
        git_tree_sha = $script:GitTreeSha
        git_tree_sha_note = if ($script:GitTreeSha) { 'Returned by the captured Hub metadata response.' } else { 'No Git tree SHA was exposed in the captured Hub metadata response; none is inferred.' }
        raw_repository_info_sha256 = $script:RawMetadataSha256
        complete_revision_files = @($treeFiles | Sort-Object -Property path)
    }
    Write-JsonFile -Path (Join-Path $script:EvidenceDirectory 'revision-tree.json') -Value $treeDocument
    $xetDocument = [ordered]@{
        repository_id = $script:RepositoryId
        revision = $script:RequiredRevision
        note = 'Xet identifiers are upstream metadata, not substitutes for actual downloaded-file SHA-256.'
        files = @($treeFiles | ForEach-Object {
            [ordered]@{
                path = $_.path
                git_blob_sha1 = $_.git_blob_sha1
                lfs_metadata = $_.lfs_metadata
                xet_hash = $_.xet_hash
                upstream_content_sha256 = $_.upstream_content_sha256
            }
        })
    }
    Write-JsonFile -Path (Join-Path $script:EvidenceDirectory 'xet-metadata.json') -Value $xetDocument

    $script:DownloadCommand = 'hf download ' + $script:RepositoryId + ' ' +
        ($script:RequiredFiles -join ' ') + ' --revision ' + $script:RequiredRevision +
        ' --local-dir "' + $script:ArtifactsDirectory + '"'
    $environmentDocument = [ordered]@{
        acquisition_started_at_utc = $startedUtc
        metadata_retrieved_at_utc = $script:MetadataRetrievedUtc
        metadata_http_status = $script:MetadataStatusCode
        raw_metadata_response_sha256 = $script:RawMetadataSha256
        canonical_endpoint = $script:CanonicalEndpoint
        metadata_response_uri = $rawMetadata.FinalUri
        repository_id = $script:RepositoryId
        requested_revision = $script:RequiredRevision
        resolved_commit_sha = $script:ResolvedCommitSha
        powershell_version = $PSVersionTable.PSVersion.ToString()
        python_version = $script:PythonVersion
        huggingface_hub_version = $script:HubVersion
        hf_cli_version = $script:HfCliVersion
        hf_cli_version_source = $script:HfCliVersionSource
        hf_python_link_verified = $true
        hf_python_link_method = $script:HfPythonLinkMethod
        exact_download_command = $script:DownloadCommand
        hf_download_cli_available = $true
        hf_download_supports_revision_and_local_dir = $true
        implicit_token_use_disabled = $true
        python_bytecode_writes_disabled = $true
        hf_cache_isolated_from_user_cache = $true
        isolated_cache_scope = 'new hf-cache directory inside this new output package'
        isolated_cache_removed_after_verification = $false
        git_tree_sha = $script:GitTreeSha
    }
    Write-JsonFile -Path (Join-Path $script:EvidenceDirectory 'environment.json') -Value $environmentDocument
    Write-AcquisitionLog ('Resolved commit verified: ' + $script:ResolvedCommitSha)
    Write-AcquisitionLog ('Complete file listing captured; file count: ' + $siblings.Count)

    $downloadArgs = @('download', $script:RepositoryId) + $script:RequiredFiles + @(
        '--revision', $script:RequiredRevision,
        '--local-dir', $script:ArtifactsDirectory
    )
    Write-AcquisitionLog ('Exact download operation: ' + $script:DownloadCommand)
    Write-AcquisitionLog 'Starting the official hf download command; command output is suppressed to prevent accidental credential disclosure.'
    & $hfExe @downloadArgs *> $null
    $downloadExitCode = $LASTEXITCODE
    Write-AcquisitionLog ('hf download exit code: ' + $downloadExitCode)
    if ($downloadExitCode -ne 0) { throw ('hf download failed with exit code ' + $downloadExitCode) }

    $artifactChildren = @(Get-ChildItem -LiteralPath $script:ArtifactsDirectory -Force)
    $unexpectedChildren = @($artifactChildren | Where-Object {
        ($script:RequiredFiles -cnotcontains $_.Name) -and ($_.Name -cne '.cache')
    })
    if ($unexpectedChildren.Count -gt 0) {
        throw ('Unexpected item in artifacts directory: ' + (($unexpectedChildren | ForEach-Object { $_.Name }) -join ', '))
    }
    $downloadCache = Join-Path $script:ArtifactsDirectory '.cache'
    if (Test-Path -LiteralPath $downloadCache) {
        $cacheItem = Get-Item -LiteralPath $downloadCache -Force -ErrorAction Stop
        if (-not $cacheItem.PSIsContainer -or (($cacheItem.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0)) {
            throw 'hf local-dir cache is not a normal directory; refusing to move it into evidence.'
        }
        $cacheDestination = Join-Path $script:EvidenceDirectory 'hf-download-cache-metadata'
        if (Test-Path -LiteralPath $cacheDestination) { throw 'Evidence cache destination unexpectedly exists.' }
        Move-Item -LiteralPath $downloadCache -Destination $cacheDestination -ErrorAction Stop | Out-Null
        Write-AcquisitionLog 'Moved hf local-dir bookkeeping metadata into evidence/hf-download-cache-metadata.'
    }

    $measureCode = @'
import hashlib, json, os, stat, sys
path = sys.argv[1]
before = os.stat(path, follow_symlinks=False)
if not stat.S_ISREG(before.st_mode):
    raise SystemExit("artifact is not a regular file")
size = before.st_size
sha256 = hashlib.sha256()
git_blob = hashlib.sha1()
git_blob.update(("blob %d\0" % size).encode("ascii"))
read_size = 0
with open(path, "rb") as stream:
    while True:
        block = stream.read(4 * 1024 * 1024)
        if not block:
            break
        read_size += len(block)
        sha256.update(block)
        git_blob.update(block)
after = os.stat(path, follow_symlinks=False)
if read_size != size or after.st_size != size or before.st_mtime_ns != after.st_mtime_ns:
    raise SystemExit("artifact changed during hashing")
print(json.dumps({"size_bytes": size, "sha256": sha256.hexdigest(), "git_blob_sha1": git_blob.hexdigest()}))
'@
    $measureScriptPath = Join-Path $script:EvidenceDirectory 'measure_artifact.py'
    Write-Utf8NoBom -Path $measureScriptPath -Text $measureCode
    $shaRecords = New-Object 'System.Collections.Generic.List[object]'
    $gitRecords = New-Object 'System.Collections.Generic.List[object]'
    $script:FileResults = @()
    foreach ($fileName in $script:RequiredFiles) {
        $filePath = Join-Path $script:ArtifactsDirectory $fileName
        if (-not (Test-Path -LiteralPath $filePath -PathType Leaf)) {
            throw ('Downloaded artifact is missing: ' + $fileName)
        }
        $fileItem = Get-Item -LiteralPath $filePath
        if (($fileItem.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
            throw ('Downloaded artifact is a reparse point or symlink: ' + $fileName)
        }
        $measurementOutput = & $pythonExe $measureScriptPath $filePath 2>&1
        $measurementExitCode = $LASTEXITCODE
        if ($measurementExitCode -ne 0) {
            throw ('Could not hash downloaded artifact ' + $fileName + ' (Python exit code ' + $measurementExitCode + ').')
        }
        try {
            $measurementJson = (($measurementOutput | Out-String).Trim())
            $measurement = ConvertFrom-Json -InputObject $measurementJson
        } catch {
            throw ('Hasher returned invalid measurement JSON for ' + $fileName + '.')
        }
        $entry = $entriesByName[$fileName]
        $upstreamSize = Get-UpstreamSize $entry
        $upstreamSha = Get-UpstreamSha256 $entry
        $upstreamBlob = Get-UpstreamBlobId $entry
        $upstreamXet = Get-UpstreamXetHash $entry
        $hasPointerMetadata = Test-HasStoragePointerMetadata $entry

        if ([long]$measurement.size_bytes -ne [long]$upstreamSize) {
            throw ('Downloaded size differs from canonical metadata for ' + $fileName)
        }
        if ($upstreamSha) {
            if ([string]$measurement.sha256 -ine $upstreamSha) {
                throw ('Downloaded SHA-256 differs from canonical content SHA-256 for ' + $fileName)
            }
        } elseif ($hasPointerMetadata) {
            throw ('Cannot verify materialized content: LFS/Xet metadata has no canonical content SHA-256 for ' + $fileName)
        }

        $gitBlobMatch = $null
        if (-not $hasPointerMetadata) {
            if (-not $upstreamBlob) { throw ('Canonical Git blob SHA-1 is unavailable for ordinary file ' + $fileName) }
            $gitBlobMatch = ([string]$measurement.git_blob_sha1 -ieq $upstreamBlob)
            if (-not $gitBlobMatch) { throw ('Git blob SHA-1 mismatch for ' + $fileName) }
        }

        $knownReference = $script:ReferenceValues[$fileName]
        if ($null -ne $knownReference) {
            if ([long]$measurement.size_bytes -ne [long]$knownReference.Size -or
                [string]$measurement.sha256 -ine $knownReference.Sha256 -or
                $upstreamXet -ine $knownReference.XetHash) {
                throw ('Downloaded artifact or pinned upstream metadata disagrees with the stated reference for ' + $fileName)
            }
        }

        $identityMethod = if ($upstreamSha) { 'upstream_content_sha256' } else { 'ordinary_git_blob_sha1' }
        $shaRecords.Add([ordered]@{
            path = $fileName
            upstream_size_bytes = [long]$upstreamSize
            actual_size_bytes = [long]$measurement.size_bytes
            actual_sha256 = [string]$measurement.sha256
            upstream_content_sha256 = $upstreamSha
            sha256_matches_upstream_content_identity = if ($upstreamSha) { $true } else { $null }
            upstream_git_blob_sha1 = $upstreamBlob
            xet_identifier = $upstreamXet
            content_identity_verified_by = $identityMethod
            size_matches_upstream = $true
        })
        $gitRecords.Add([ordered]@{
            path = $fileName
            actual_content_git_blob_sha1 = [string]$measurement.git_blob_sha1
            upstream_git_blob_sha1 = $upstreamBlob
            upstream_blob_semantics = if ($hasPointerMetadata) { 'Pointer/object metadata only; not compared to materialized file bytes.' } else { 'Ordinary Git file content.' }
            actual_blob_matches_upstream = $gitBlobMatch
        })
        $script:FileResults += [pscustomobject]@{
            Path = $fileName
            UpstreamSize = [long]$upstreamSize
            ActualSize = [long]$measurement.size_bytes
            UpstreamBlobId = if ($upstreamBlob) { $upstreamBlob } else { 'unavailable' }
            UpstreamSha256 = if ($upstreamSha) { $upstreamSha } else { 'unavailable' }
            XetHash = if ($upstreamXet) { $upstreamXet } else { 'unavailable' }
            ActualSha256 = [string]$measurement.sha256
            GitBlobMatch = if ($null -eq $gitBlobMatch) { 'not-comparable-pointer' } elseif ($gitBlobMatch) { 'yes' } else { 'no' }
            ContentIdentityCheck = if ($upstreamSha) { 'upstream SHA-256 matched' } elseif ($gitBlobMatch) { 'canonical Git blob SHA-1 matched' } else { 'unverified' }
        }
        Write-AcquisitionLog ('Verified local size and available canonical content identity for ' + $fileName)
    }

    $finalArtifactChildren = @(Get-ChildItem -LiteralPath $script:ArtifactsDirectory -Force)
    if ($finalArtifactChildren.Count -ne $script:RequiredFiles.Count) {
        throw 'Final artifacts directory does not contain exactly the six required files.'
    }
    foreach ($finalItem in $finalArtifactChildren) {
        if (($script:RequiredFiles -cnotcontains $finalItem.Name) -or $finalItem.PSIsContainer -or
            (($finalItem.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0)) {
            throw ('Unexpected, non-file, or reparse item remains in artifacts: ' + $finalItem.Name)
        }
    }

    if (Test-Path -LiteralPath $script:CacheDirectory) {
        $hfCacheItem = Get-Item -LiteralPath $script:CacheDirectory -Force -ErrorAction Stop
        if (-not $hfCacheItem.PSIsContainer -or (($hfCacheItem.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0)) {
            throw 'The isolated HF cache is not a normal directory; refusing to remove it.'
        }
        $hfCacheChildren = @(Get-ChildItem -LiteralPath $script:CacheDirectory -Force -Recurse -ErrorAction Stop)
        $hfCacheReparse = @($hfCacheChildren | Where-Object { ($_.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0 })
        if ($hfCacheReparse.Count -gt 0) {
            throw 'The isolated HF cache contains a reparse point; refusing to remove it.'
        }
        Remove-Item -LiteralPath $script:CacheDirectory -Recurse -Force -ErrorAction Stop
    }
    if (Test-Path -LiteralPath $script:CacheDirectory) {
        throw 'The isolated HF cache could not be removed after artifact verification.'
    }
    $environmentDocument['isolated_cache_removed_after_verification'] = $true
    Write-JsonFile -Path (Join-Path $script:EvidenceDirectory 'environment.json') -Value $environmentDocument
    Write-AcquisitionLog 'Removed the new output-local HF cache after verifying all six artifacts; the user cache was not used.'

    $shaManifest = [ordered]@{
        created_at_utc = [DateTime]::UtcNow.ToString('o')
        repository_id = $script:RepositoryId
        revision = $script:RequiredRevision
        resolved_commit_sha = $script:ResolvedCommitSha
        files = @($shaRecords)
    }
    Write-JsonFile -Path (Join-Path $script:EvidenceDirectory 'sha256-manifest.json') -Value $shaManifest
    $gitManifest = [ordered]@{
        created_at_utc = [DateTime]::UtcNow.ToString('o')
        repository_id = $script:RepositoryId
        revision = $script:RequiredRevision
        resolved_commit_sha = $script:ResolvedCommitSha
        git_tree_sha = $script:GitTreeSha
        files = @($gitRecords)
    }
    Write-JsonFile -Path (Join-Path $script:EvidenceDirectory 'git-blob-manifest.json') -Value $gitManifest

    Write-AcquisitionLog 'All six requested files matched the available canonical metadata and pinned reference checks.'
    Write-AcquisitionLog 'Acquisition is pending independent evidence review; no trust flag is promoted.'
    Write-ProvenanceReport -Status 'ACQUIRED_PENDING_INDEPENDENT_REVIEW'
    Write-HandoffStatus -Status 'ACQUIRED_PENDING_INDEPENDENT_REVIEW' -Message 'All six downloads, metadata checks, and local identity checks completed.'
    Write-Host ('Handoff package prepared at: ' + $script:OutputRoot)
    Write-Host 'Do not copy artifacts into models/qwen3 or enable trust flags until the evidence package is independently accepted.'
    exit 0
} catch {
    Write-ReportFailure -Message $_.Exception.Message
    [Console]::Error.WriteLine((Protect-LogText $_.Exception.Message))
    exit 1
}
